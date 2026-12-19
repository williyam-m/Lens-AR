"""Ephemeral live rooms with browser profiles and a durable reward ledger."""
from __future__ import annotations

import asyncio
import json
import os
import secrets
import sqlite3
import time
from collections import Counter, deque
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo
from typing import Literal

import h3
from fastapi import APIRouter, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from app.config import DATA_DIR

COOKIE = "lens_member"
DB = os.getenv("LENSAI_COMMUNITY_DB", str(DATA_DIR / "community.sqlite3"))
REWARDS = {
    "credit": {"label": "₹50 shopping credit", "cost": 10, "amount": 50},
    "coupon": {"label": "₹150 eyewear coupon", "cost": 25, "amount": 150},
    "discount": {"label": "10% off your cart", "cost": 40, "percent": 10},
}
POINTS = {"join": 2, "vote": 5, "heart": 3, "daily": 10}


def connect():
    db = sqlite3.connect(DB)
    db.row_factory = sqlite3.Row
    return db


def today():
    return datetime.now(ZoneInfo("Asia/Kolkata")).date().isoformat()


def init_db():
    with closing(connect()) as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS members (
            id TEXT PRIMARY KEY, name TEXT NOT NULL, balance INTEGER DEFAULT 0 CHECK(balance >= 0),
            earned INTEGER DEFAULT 0);
        CREATE TABLE IF NOT EXISTS activity (
            member TEXT, kind TEXT, event TEXT, day TEXT, PRIMARY KEY(member,kind,event));
        CREATE TABLE IF NOT EXISTS reports (
            id INTEGER PRIMARY KEY, session TEXT NOT NULL, title TEXT NOT NULL,
            reporter TEXT NOT NULL, subject TEXT NOT NULL, target TEXT NOT NULL,
            reason TEXT NOT NULL, details TEXT NOT NULL, evidence TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP, status TEXT DEFAULT 'pending',
            UNIQUE(session, reporter, target));
        CREATE TABLE IF NOT EXISTS wallet (
            code TEXT PRIMARY KEY, member TEXT, reward TEXT, used INTEGER DEFAULT 0);
        """)


def member(db, cookies):
    return db.execute("SELECT * FROM members WHERE id=?", (cookies.get(COOKIE),)).fetchone()


def award(uid, kind, room):
    day = today()
    with closing(connect()) as db, db:
        def grant(action, key):
            inserted = db.execute("INSERT OR IGNORE INTO activity VALUES (?,?,?,?)",
                                  (uid, action, key, day)).rowcount
            return inserted * POINTS[action]

        gain = grant(kind, room)
        if gain and kind == "vote":
            count = db.execute("SELECT count(*) FROM activity WHERE member=? AND kind='vote' AND day=?",
                               (uid, day)).fetchone()[0]
            if count == 3:
                gain += grant("daily", day)
        if gain:
            db.execute("UPDATE members SET balance=balance+?, earned=earned+? WHERE id=?", (gain, gain, uid))
        return gain


def profile(db, row):
    uid = row["id"]
    votes = db.execute("""SELECT count(*), count(*) FILTER (WHERE day=?) FROM activity
                        WHERE member=? AND kind='vote'""", (today(), uid)).fetchone()
    badges = [name for n, name in [(1, "Style scout"), (3, "Frame expert"), (10, "Trendsetter")] if votes[0] >= n]
    leaders = db.execute("""SELECT name, earned FROM members WHERE earned>0
                          ORDER BY earned DESC, name LIMIT 10""")
    wallet = db.execute("SELECT code,reward FROM wallet WHERE member=? AND used=0", (uid,))
    return dict(name=row["name"], points=row["balance"], earned=row["earned"], badges=badges,
                votesToday=votes[1], rewards=REWARDS, leaders=[dict(r) for r in leaders],
                wallet=[dict(r) for r in wallet])


class Location(BaseModel):
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)

    def cell(self):
        return h3.latlng_to_cell(self.lat, self.lon, 8)


class RewardRequest(BaseModel):
    reward: str


class ApplyRequest(BaseModel):
    code: str


class RoomRequest(BaseModel):
    room: str = Field(min_length=32, max_length=32)


class CommentRequest(RoomRequest):
    text: str = Field(min_length=1, max_length=240)


class ReportRequest(RoomRequest):
    reason: Literal["harassment", "inappropriate", "spam", "privacy", "other"]
    details: str = Field(default="", max_length=500)
    comment: int | None = Field(default=None, gt=0)


@dataclass
class Room:
    owner: str
    name: str
    title: str
    cells: set[str]
    radius: int
    key: str = field(default_factory=lambda: secrets.token_urlsafe(24))
    viewers: dict = field(default_factory=dict)
    looks: dict = field(default_factory=dict)
    votes: dict = field(default_factory=dict)
    hearts: set = field(default_factory=set)
    # Keep moderation metadata and the private invite out of public chat records.
    report_id: str = field(default_factory=lambda: secrets.token_hex(16))
    comments: dict = field(default_factory=dict)
    sequence: int = 0
    last_comment: dict = field(default_factory=dict)
    posts: deque = field(default_factory=deque)
    current: str = ""
    image: bytes | None = None
    host_queue: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(maxsize=1))

    def summary(self):
        return dict(id=self.key, title=self.title, host=self.name, public=bool(self.cells),
                    radius=self.radius, viewers=len(self.viewers), hearts=len(self.hearts))

    def publish(self):
        counts = Counter(self.votes.values())
        looks = [{**look, "votes": counts[key]} for key, look in self.looks.items()]
        data = dict(type="state", **self.summary(), looks=looks, current=self.current,
                    comments=[item for _, item in self.comments.values()])
        if self.host_queue.full():
            self.host_queue.get_nowait()
        self.host_queue.put_nowait(data)
        for uid, peer in self.viewers.items():
            peer.state = dict(data, vote=self.votes.get(uid), liked=uid in self.hearts)
            peer.changed.set()


@dataclass
class Peer:
    # Slow viewers skip old images instead of growing a video queue.
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    state: dict | None = None
    image: bytes | None = None
    gain: int = 0
    ended: bool = False

    async def send(self, ws):
        while True:
            await self.changed.wait()
            self.changed.clear()
            if self.ended:
                await ws.send_json({"type": "ended"})
                return
            if self.state:
                data, self.state = self.state, None
                gain, self.gain = self.gain, 0
                await ws.send_json(dict(data, gain=gain))
            if self.image:
                image, self.image = self.image, None
                await asyncio.wait_for(ws.send_bytes(image), 8)


async def follow(room, uid, ws, peer):
    if uid == room.owner or uid in room.viewers or len(room.viewers) >= 100:
        raise ValueError("Already connected or room full")
    peer.gain = award(uid, "join", room.key)
    room.viewers[uid] = peer
    room.publish()
    try:
        window, changes = time.monotonic(), 0
        while True:
            data = await ws.receive_json()
            if peer.ended or not isinstance(data, dict):
                return
            now = time.monotonic()
            if now - window >= 1:
                window, changes = now, 0
            changes += 1
            if changes > 10:
                continue
            action = data.get("type")
            if action == "leave":
                return
            if action == "heart" and uid not in room.hearts:
                room.hearts.add(uid)
            elif action == "vote" and data.get("id") in room.looks:
                room.votes[uid] = data["id"]
            else:
                continue
            peer.gain += award(uid, action, room.key)
            room.publish()
    finally:
        room.viewers.pop(uid, None)
        if not peer.ended:
            room.publish()


async def broadcast(room, ws, catalog):
    last_image = last_look = 0
    deadline = time.monotonic() + 3600
    room.publish()
    while time.monotonic() < deadline:
        msg = await asyncio.wait_for(ws.receive(), 20)
        if msg["type"] == "websocket.disconnect":
            return
        now = time.monotonic()
        image = msg.get("bytes")
        if image is not None:
            if now - last_image < .055:
                continue
            if len(image) > 240000 or not image.startswith(b'\xff\xd8\xff') or not room.current:
                raise ValueError("Invalid video frame")
            last_image = now
            room.image = image
            for peer in room.viewers.values():
                peer.image = image
                peer.changed.set()
            continue
        data = json.loads(msg["text"])
        if data.get("type") == "leave":
            return
        if data.get("type") != "look" or now - last_look < .05:
            continue
        last_look = now
        fid = str(data.get("id", ""))
        frame = catalog.get(fid)
        if frame and not fid.startswith("custom-"):
            look = dict(id=fid, name=frame.name, thumb=f"/api/frames/{fid}/thumb?v=2")
        elif fid.startswith("design-") and len(fid) <= 100:
            look = dict(id=fid, name=str(data.get("name", "Custom frame"))[:60], thumb=None)
        else:
            raise ValueError("Unknown frame")
        if fid not in room.looks and len(room.looks) >= 60:
            raise ValueError("Frame limit reached")
        room.looks[fid] = look
        room.current = fid
        room.publish()


async def duplex(reader, writer):
    tasks = [asyncio.create_task(reader), asyncio.create_task(writer)]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def community_router(catalog):
    init_db()
    api = APIRouter(prefix="/api/community")
    rooms: dict[str, Room] = {}

    @api.get("/me")
    def me(request: Request, response: Response):
        response.headers["Cache-Control"] = "private, no-store"
        with closing(connect()) as db, db:
            row = member(db, request.cookies)
            if not row:
                uid = secrets.token_urlsafe(32)
                name = "Stylist " + secrets.token_hex(3).upper()
                db.execute("INSERT INTO members(id,name) VALUES (?,?)", (uid, name))
                response.set_cookie(COOKIE, uid, httponly=True, samesite="lax",
                                    secure=request.url.scheme == "https", max_age=31536000)
                row = member(db, {COOKIE: uid})
            return profile(db, row)

    @api.post("/redeem")
    def redeem(body: RewardRequest, request: Request):
        reward = REWARDS.get(body.reward)
        if not reward:
            raise HTTPException(400, "Unknown reward")
        uid = request.cookies.get(COOKIE)
        with closing(connect()) as db, db:
            cost = reward["cost"]
            if not db.execute("UPDATE members SET balance=balance-? WHERE id=? AND balance>=?",
                              (cost, uid, cost)).rowcount:
                raise HTTPException(409, "Not enough points")
            code = "LK-" + secrets.token_hex(6).upper()
            db.execute("INSERT INTO wallet(code,member,reward) VALUES (?,?,?)", (code, uid, body.reward))
            return profile(db, member(db, request.cookies))

    @api.post("/apply")
    def apply(body: ApplyRequest, request: Request):
        with closing(connect()) as db, db:
            row = db.execute("""UPDATE wallet SET used=1 WHERE member=? AND code=? AND used=0
                                RETURNING reward""", (request.cookies.get(COOKIE), body.code)).fetchone()
            if not row:
                raise HTTPException(409, "Coupon unavailable or already used")
            return REWARDS[row["reward"]]

    @api.post("/nearby")
    async def nearby(location: Location, request: Request):
        cell = location.cell()
        return [r.summary() for r in rooms.values() if cell in r.cells and r.image
                and r.owner != request.cookies.get(COOKIE)]

    def participant(request, key):
        room = rooms.get(key)
        uid = request.cookies.get(COOKIE)
        if not room or (uid != room.owner and uid not in room.viewers):
            raise HTTPException(403, "Join this live session first.")
        return room, uid

    @api.post("/comment")
    async def comment(body: CommentRequest, request: Request):
        room, uid = participant(request, body.room)
        text = " ".join(body.text.split())
        if not text:
            raise HTTPException(422, "Enter a comment.")
        now = time.monotonic()
        while room.posts and now - room.posts[0] >= 1:
            room.posts.popleft()
        if len(room.posts) >= 8 or now - room.last_comment.get(uid, -10) < 1.5:
            raise HTTPException(429, "Wait a moment before commenting again.")
        with closing(connect()) as db:
            name = member(db, request.cookies)["name"]
        room.last_comment[uid] = now
        room.posts.append(now)
        room.sequence += 1
        item = dict(id=room.sequence, name=name, text=text, creator=uid == room.owner)
        room.comments[room.sequence] = (uid, item)
        if len(room.comments) > 40:
            del room.comments[next(iter(room.comments))]
        room.publish()
        return {"ok": True}

    @api.post("/comment/{number}/remove")
    async def remove_comment(number: int, body: RoomRequest, request: Request):
        room, uid = participant(request, body.room)
        if uid != room.owner:
            raise HTTPException(403, "Only the creator can remove comments.")
        if room.comments.pop(number, None):
            room.publish()
        return {"ok": True}

    @api.post("/report")
    async def report(body: ReportRequest, request: Request):
        room, uid = participant(request, body.room)
        subject, target, evidence = room.owner, "creator", None
        if body.comment is not None:
            if uid != room.owner:
                raise HTTPException(403, "Only the creator can report audience comments.")
            if body.comment not in room.comments:
                raise HTTPException(404, "This comment is no longer available.")
            subject, item = room.comments[body.comment]
            target, evidence = str(body.comment), item["text"]
        if subject == uid:
            raise HTTPException(403, "You cannot report yourself.")
        with closing(connect()) as db, db:
            db.execute("""INSERT INTO reports
                (session,title,reporter,subject,target,reason,details,evidence)
                VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(session, reporter, target) DO NOTHING""",
                (room.report_id, room.title, uid, subject, target, body.reason,
                 body.details.strip(), evidence))
        return {"ok": True}

    @api.websocket("/live")
    async def live(ws: WebSocket):
        origin = ws.headers.get("origin")
        expected = ("https" if ws.url.scheme == "wss" else "http") + "://" + ws.headers["host"]
        with closing(connect()) as db:
            row = member(db, ws.cookies)
        if not row or origin != expected:
            await ws.close(code=1008)
            return
        await ws.accept()
        uid = row["id"]
        try:
            hello = await asyncio.wait_for(ws.receive_json(), 12)
            if hello["type"] == "host":
                if any(r.owner == uid for r in rooms.values()):
                    raise ValueError("Already hosting")
                public = hello["mode"] == "public"
                radius = int(hello["radius"]) if public else 0
                if not 0 <= radius <= 5 or hello["mode"] not in ("private", "public"):
                    raise ValueError("Invalid audience")
                cells = set(h3.grid_disk(Location(**hello["location"]).cell(), radius)) if public else set()
                title = str(hello["title"]).strip()[:60] or "Help me choose my frames"
                room = Room(uid, row["name"], title, cells, radius)
                rooms[room.key] = room

                async def updates():
                    while True:
                        await ws.send_json(await room.host_queue.get())

                try:
                    await duplex(broadcast(room, ws, catalog), updates())
                finally:
                    rooms.pop(room.key, None)
                    for peer in room.viewers.values():
                        peer.ended = True
                        peer.changed.set()
            elif hello["type"] == "join":
                room = rooms.get(hello["id"])
                if not room or (room.cells and
                        Location(**hello["location"]).cell() not in room.cells):
                    raise ValueError("Room unavailable")
                peer = Peer(image=room.image)
                await duplex(follow(room, uid, ws, peer), peer.send(ws))
            if ws.client_state.name != "DISCONNECTED":
                await ws.close()
        except WebSocketDisconnect:
            pass
        except (KeyError, TypeError, ValueError, TimeoutError, AttributeError):
            await ws.close(code=1008)

    return api
