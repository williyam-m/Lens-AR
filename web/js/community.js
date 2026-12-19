// The private invitation stays in the URL fragment and is sent only over
// the live socket, never in HTTP request paths, referrers or discovery.
const $ = id => document.getElementById(id);
const money = n => '₹' + n.toLocaleString('en-IN');
function element(tag, text, cls) {
  const e = document.createElement(tag);
  if (text != null) e.textContent = text;
  if (cls) e.className = cls;
  return e;
}
function button(label, action, cls = 'btn btn--ghost sm') {
  const b = element('button', label, cls);
  b.onclick = action;
  return b;
}
function locate() {
  return new Promise((resolve, reject) => {
    const deny = () => reject(Error('Allow location access to use nearby sessions. Private links work without location.'));
    if (!navigator.geolocation) return deny();
    navigator.geolocation.getCurrentPosition(({ coords }) =>
      resolve({ lat: coords.latitude, lon: coords.longitude }), deny, { maximumAge: 30000, timeout: 12000 });
  });
}

export function setupCommunity({ show, openCamera, studio, api, toast, cart, renderCart }) {
  const call = (path, data) => api('/api/community/' + path, data ? {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data),
  } : { cache: 'no-store' });
  let me, socket, room, streamTimer, discoveryTimer, nearbyLocation, objectUrl, profileRequest;
  let hosting = false, version = 0, applied = null;
  let invite;

  function renderProfile(data) {
    me = data;
    $('myName').textContent = me.name;
    $('myBalance').textContent = me.points + ' Lenskart Points';
    $('challengeProgress').value = Math.min(me.votesToday, 3);
    $('challengeText').textContent = (me.votesToday >= 3 ? 'Complete · +10 points' : me.votesToday + ' of 3 votes') + ' · Resets at midnight IST';
    $('badges').replaceChildren(...me.badges.map(name => element('span', name)));
    if (!me.badges.length) $('badges').textContent = 'Vote to earn your first badge.';
    $('ranking').replaceChildren(...me.leaders.map((leader, index) => {
      const row = element('li', (index + 1) + '. ' + leader.name);
      row.append(element('b', leader.earned + ' pts'));
      return row;
    }));
    if (!me.leaders.length) $('ranking').textContent = 'Join a session to be the first on the board.';
    $('offers').replaceChildren();
    for (const [key, offer] of Object.entries(me.rewards)) {
      const row = element('div', null, 'offer');
      const title = element('strong', offer.label);
      title.append(element('small', offer.cost + ' points'));
      const redeem = button('Redeem', async () => {
        redeem.disabled = true;
        try {
          renderProfile(await call('redeem', { reward: key }));
          toast('Coupon added to your wallet');
        } catch (e) { redeem.disabled = false; toast(e.message, true); }
      });
      redeem.disabled = me.points < offer.cost;
      row.append(title, redeem);
      $('offers').append(row);
    }
    $('wallet').replaceChildren(...me.wallet.map(c => {
      const row = element('div', me.rewards[c.reward].label, 'offer');
      row.append(element('code', c.code));
      return row;
    }));
    if (!me.wallet.length) $('wallet').textContent = 'No unused coupons yet.';
  }

  async function refresh() {
    if (!me && profileRequest) return profileRequest;
    const request = call('me').then(data => {
      if (profileRequest === request) renderProfile(data);
    }).finally(() => { if (profileRequest === request) profileRequest = null; });
    profileRequest = request;
    return request;
  }

  function cartOffers() {
    const el = $('cartReward');
    el.replaceChildren();
    if (!cart.length) { applied = null; return; }
    const sum = cart.reduce((total, item) => total + item.price, 0);
    const savings = applied ? Math.min(sum, applied.amount || Math.round(sum * applied.percent / 100)) : 0;
    if (applied) el.append(element('p', applied.label + ' applied · −' + money(savings)));
    el.append(element('strong', 'Cart total ' + money(sum)));
    if (!applied && me?.wallet.length) {
      el.append(element('p', 'Apply one coupon to this cart. It will be used immediately.'));
      for (const c of me.wallet) {
        const use = button('Apply ' + me.rewards[c.reward].label + ' · ' + c.code, async () => {
          el.querySelectorAll('button').forEach(b => b.disabled = true);
          try {
            applied = await call('apply', { code: c.code });
            me.wallet = me.wallet.filter(x => x.code !== c.code);
            renderProfile(me);
          } catch (e) { toast(e.message, true); }
          renderCart();
        });
        el.append(use);
      }
    }
  }

  const chat = $('liveChat'), log = $('chatLog'), report = $('reportDialog');
  let reportTarget = null;
  const reported = new Set();

  function resetChat() {
    chat.hidden = true;
    log.replaceChildren();
    $('commentForm').reset();
    $('commentStatus').textContent = '';
    $('commentForm').querySelector('button').disabled = false;
    $('reportCreator').disabled = true;
    $('reportCreator').textContent = 'Report creator';
    report.close();
    reported.clear();
  }

  function openReport(comment) {
    if (!room) return;
    reportTarget = comment?.id ?? null;
    $('reportForm').reset();
    $('reportTitle').textContent = comment ? 'Report comment' : 'Report creator';
    $('reportSubject').textContent = comment ? comment.name + ' · ' + comment.text : room.host + ' · ' + room.title;
    $('reportError').textContent = '';
    $('submitReport').disabled = false;
    report.showModal();
  }
  $('reportCreator').onclick = () => openReport();
  $('cancelReport').onclick = () => report.close();
  $('reportForm').onsubmit = async event => {
    event.preventDefault();
    const id = room.id, target = reportTarget;
    $('submitReport').disabled = true;
    try {
      await call('report', { room: id, comment: target, reason: $('reportReason').value, details: $('reportDetails').value });
      if (room?.id !== id) return;
      reported.add(target);
      renderChat(room);
      if (reportTarget === target) report.close();
      toast('Report submitted privately.');
    } catch (error) {
      if (room?.id !== id || reportTarget !== target) return;
      $('reportError').textContent = error.message;
      $('submitReport').disabled = false;
    }
  };

  $('commentForm').onsubmit = async event => {
    event.preventDefault();
    const input = $('commentText'), sendButton = event.currentTarget.querySelector('button');
    const text = input.value.trim();
    if (!text || !room || sendButton.disabled) return;
    const id = room.id;
    sendButton.disabled = true;
    $('commentStatus').textContent = '';
    try {
      await call('comment', { room: id, text });
      if (room?.id === id && input.value.trim() === text) input.value = '';
    } catch (error) {
      if (room?.id === id) $('commentStatus').textContent = error.message;
    } finally {
      if (room?.id === id) sendButton.disabled = false;
    }
  };

  function renderChat(data) {
    if (chat.hidden) {
      $(hosting ? 'hostVotes' : 'viewerChat').append(chat);
      chat.hidden = false;
    }
    if (!hosting) {
      $('reportCreator').disabled = reported.has(null);
      $('reportCreator').textContent = reported.has(null) ? 'Creator reported' : 'Report creator';
    }
    // Reconcile the bounded snapshot so votes never reset focus or announce old messages.
    const atBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 30;
    const ids = new Set(data.comments.map(c => String(c.id)));
    for (const row of [...log.children]) if (!ids.has(row.dataset.id)) row.remove();
    for (const c of data.comments) {
      let row = log.querySelector('[data-id="' + c.id + '"]');
      if (!row) {
        row = element('div', null, 'comment');
        row.dataset.id = c.id;
        row.append(element('strong', c.creator ? c.name + ' · Creator' : c.name), document.createTextNode(c.text));
        if (hosting) {
          const actions = element('div');
          if (!c.creator) actions.append(button('Report', () => openReport(c), 'link flag'));
          actions.append(button('Remove', async () => {
            try { await call('comment/' + c.id + '/remove', { room: data.id }); }
            catch (e) { toast(e.message, true); }
          }, 'link'));
          row.append(actions);
        }
        log.append(row);
      }
      if (hosting && reported.has(c.id)) {
        const flag = row.querySelector('.flag');
        flag.textContent = 'Reported';
        flag.disabled = true;
      }
    }
    if (atBottom) log.scrollTop = log.scrollHeight;
  }

  function stop() {
    resetChat();
    version++;
    clearInterval(discoveryTimer);
    clearInterval(streamTimer);
    if (socket) {
      send({ type: 'leave' });
      socket.close();
    }
    socket = room = null;
    hosting = false;
    $('goLive').hidden = false;
    $('onAir').hidden = $('hostVotes').hidden = true;
    $('liveSetup').close();
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = null;
    $('streamImage').removeAttribute('src');
  }

  function home(message) {
    show('community');
    $('invitation').hidden = !invite;
    refresh().catch(e => toast(e.message, true));
    if (nearbyLocation) discover();
    if (message) toast(message);
  }
  $('navCommunity').onclick = () => home();
  $('leaveRoom').onclick = () => home();
  $('socialStart').onclick = async () => {
    await openCamera();
    if (!$('studio').hidden && studio()?.stream) setup();
  };
  document.querySelectorAll('[data-page]').forEach(tab => {
    tab.onclick = () => {
      for (const b of document.querySelectorAll('[data-page]')) {
        b.classList.toggle('active', b === tab);
        $(b.dataset.page).hidden = b !== tab;
      }
      refresh().catch(e => toast(e.message, true));
    };
  });

  async function discover() {
    clearInterval(discoveryTimer);
    const id = version;
    const load = async () => {
      try {
        const rooms = await call('nearby', nearbyLocation);
        if (id !== version) return;
        $('nearbyHint').textContent = rooms.length ? 'Public sessions in your area' : 'No public sessions nearby yet. Start one or check back soon.';
        $('sessions').replaceChildren(...rooms.map(r => {
          const row = element('div', null, 'session');
          const title = element('strong', r.title);
          title.append(element('small', r.host + ' · ' + r.viewers + ' watching · ♡ ' + r.hearts));
          row.append(title, button('Join live', () => join(r.id, nearbyLocation), 'btn btn--primary sm'));
          return row;
        }));
      } catch (e) { if (id === version) $('nearbyHint').textContent = e.message; }
    };
    await load();
    if (id === version) discoveryTimer = setInterval(load, 8000);
  }
  $('locate').onclick = async () => {
    const id = version;
    $('locate').disabled = true;
    try {
      const position = await locate();
      if (id !== version) return;
      nearbyLocation = position;
      $('locate').textContent = 'Refresh location';
      await discover();
    } catch (e) { $('nearbyHint').textContent = e.message; }
    finally { $('locate').disabled = false; }
  };

  function audience() {
    const publicRoom = $('shareForm').elements.mode.value === 'public';
    $('rings').hidden = !publicRoom;
    $('sharingHint').textContent = publicRoom
      ? 'People in the selected area can discover and join. We use your location to find the centre hexagon.'
      : 'Only people with the link can join. Anyone with the link can forward it.';
    const n = Number($('radius').value);
    $('ringLabel').textContent = n ? n + (n === 1 ? ' ring' : ' rings') + ' around you' : 'Your hexagon only';
    const preview = $('hexPreview');
    const size = 2 * n + 1.4;
    preview.setAttribute('viewBox', [-size, -size, size * 2, size * 2].join(' '));
    preview.replaceChildren();
    for (let q = -n; q <= n; q++) for (let r = -n; r <= n; r++) {
      if (Math.abs(q + r) > n) continue;
      const hex = document.createElementNS('http://www.w3.org/2000/svg', 'polygon');
      hex.setAttribute('points', '0,-.94 .81,-.47 .81,.47 0,.94 -.81,.47 -.81,-.47');
      hex.setAttribute('transform', 'translate(' + Math.sqrt(3) * (q + r / 2) + ' ' + 1.5 * r + ')');
      hex.setAttribute('fill', q || r ? '#c6e6dc' : '#123c32');
      preview.append(hex);
    }
  }

  function setup() {
    $('shareForm').reset();
    $('setupError').textContent = '';
    audience();
    $('liveSetup').showModal();
  }
  $('shareForm').oninput = event => {
    if (event.target !== $('sessionTitle')) audience();
  };
  $('goLive').onclick = setup;
  $('cancelSetup').onclick = () => $('liveSetup').close();
  $('shareForm').onsubmit = async e => {
    e.preventDefault();
    const mode = $('shareForm').elements.mode.value;
    $('startBroadcast').disabled = true;
    try {
      const position = mode === 'public' ? await locate() : undefined;
      await refresh();
      if (!$('liveSetup').open) return;
      if (!studio()?.stream?.active || !studio().landmarks || !studio().look) throw Error('Face the camera and wait for a frame to appear.');
      $('liveSetup').close();
      connect({ type: 'host', title: $('sessionTitle').value, mode, radius: +$('radius').value, location: position });
    } catch (e) { $('setupError').textContent = e.message; }
    finally { $('startBroadcast').disabled = false; }
  };
  $('endBroadcast').onclick = () => {
    const winner = room?.looks.filter(l => l.votes).sort((a, b) => b.votes - a.votes)[0];
    stop();
    toast(winner ? 'Top pick · ' + winner.name + ' · ' + winner.votes + ' votes' : 'Live session ended');
  };
  $('shareLink').onclick = async () => {
    const link = location.origin + '/#live=' + room.id;
    try { await navigator.clipboard.writeText(link); toast('Private link copied'); }
    catch { window.prompt('Copy your private invitation', link); }
  };

  async function join(id, position) {
    show('watch');
    const attempt = version;
    $('roomTitle').textContent = 'Joining live…';
    $('viewerLooks').replaceChildren();
    $('sendHeart').disabled = true;
    $('audience').textContent = $('earned').textContent = '';
    try {
      await refresh();
      if (attempt === version) connect({ type: 'join', id, location: position });
    } catch (e) { if (attempt === version) home(e.message); }
  }
  $('acceptInvite').onclick = () => {
    join(invite);
    invite = null;
  };

  function startFrames(ws) {
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    let encoding = false, previous = '';
    streamTimer = setInterval(() => {
      if (ws !== socket || ws.readyState !== WebSocket.OPEN || encoding || ws.bufferedAmount > 120000) return;
      const s = studio();
      if (!s?.stream?.active || s.src?.still) { stop(); return; }
      const look = s.look;
      if (!look || !s.landmarks || !s.rig.visible) return;
      let id = look.frame?.id, name;
      if (look.type === 'design') {
        const d = look.design;
        id = ['design', d.shape, d.rim, d.material, d.color, d.lens_w, s.lensKey].join('-');
        name = d.colorName + ' ' + d.shape + ' · ' + d.lens_w + ' mm · ' + s.lensKey;
      }
      if (previous !== id) {
        ws.send(JSON.stringify({ type: 'look', id, name }));
        previous = id;
      }
      const scale = Math.min(1, 720 / Math.max(s.canvas.width, s.canvas.height));
      canvas.width = Math.round(s.canvas.width * scale);
      canvas.height = Math.round(s.canvas.height * scale);
      ctx.setTransform(-1, 0, 0, 1, canvas.width, 0);
      ctx.drawImage(s.canvas, 0, 0, canvas.width, canvas.height);
      encoding = true;
      canvas.toBlob(blob => {
        encoding = false;
        if (blob && socket === ws && ws.readyState === WebSocket.OPEN) ws.send(blob);
      }, 'image/jpeg', .78);
    }, 120);
  }

  function renderRoom(data) {
    const previous = room;
    room = data;
    renderChat(data);
    const stats = 'Live · ' + data.viewers + ' watching · ♥ ' + data.hearts;
    if (hosting) {
      $('goLive').hidden = true;
      $('onAir').hidden = $('hostVotes').hidden = false;
      $('shareLink').hidden = data.public;
      $('hostStats').textContent = stats;
    } else {
      $('roomTitle').textContent = data.title;
      $('audience').textContent = stats;
      $('sendHeart').disabled = data.liked;
      $('sendHeart').setAttribute('aria-pressed', data.liked);
      $('sendHeart').textContent = data.liked ? '♥ Sent' : '♡ Send heart';
      if (data.gain) {
        $('earned').textContent = '+' + data.gain + ' Lenskart Points';
        refresh().catch(() => {});
      }
    }
    // Keep the vote buttons in place during chat and heart updates.
    if (previous && previous.current === data.current && previous.vote === data.vote &&
        JSON.stringify(previous.looks) === JSON.stringify(data.looks)) return;
    const looks = [...data.looks].sort((a,b) => b.votes - a.votes);
    $(hosting ? 'hostLooks' : 'viewerLooks').replaceChildren(...looks.map(l => {
      const row = hosting ? element('div', null, 'choice') : button('', () => send({ type: 'vote', id: l.id }), 'choice');
      if (l.thumb) {
        const img = element('img');
        img.alt = '';
        img.src = l.thumb;
        row.append(img);
      }
      const title = element('span', l.name);
      const labels = [];
      if (l.id === data.current) labels.push('Wearing now');
      if (l.id === data.vote) labels.push('Your vote');
      if (labels.length) title.append(element('small', labels.join(' · ')));
      if (!hosting) row.setAttribute('aria-pressed', data.vote === l.id);
      row.append(title, element('strong', l.votes + (l.votes === 1 ? ' vote' : ' votes')));
      return row;
    }));
  }
  function send(event) {
    if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(event));
  }
  $('sendHeart').onclick = () => send({ type: 'heart' });

  function connect(hello) {
    hosting = hello.type === 'host';
    const ws = socket = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/api/community/live');
    if (hosting) {
      $('goLive').hidden = true;
      $('onAir').hidden = false;
      $('shareLink').hidden = true;
      $('hostStats').textContent = 'Connecting…';
    }
    ws.onopen = () => {
      if (ws !== socket) return ws.close();
      send(hello);
      if (hosting) startFrames(ws);
    };
    ws.onmessage = event => {
      if (ws !== socket) return;
      if (typeof event.data !== 'string') {
        const prev = objectUrl;
        objectUrl = URL.createObjectURL(event.data);
        $('streamImage').src = objectUrl;
        if (prev) URL.revokeObjectURL(prev);
        return;
      }
      const data = JSON.parse(event.data);
      if (data.type === 'ended') home('Live session ended');
      else renderRoom(data);
    };
    ws.onclose = () => {
      if (ws !== socket) return;
      if (hosting) { stop(); toast('Broadcast closed. Check your connection and try again.', true); }
      else home('Session ended or unavailable in your area.');
    };
  }
  window.addEventListener('pagehide', stop);
  window.addEventListener('pageshow', e => {
    if (e.persisted && !$('watch').hidden) home('Live session closed.');
  });
  function readInvite() {
    invite = location.hash.match(/^#live=([\w-]{32})$/)?.[1];
    if (!invite) return;
    for (const tab of document.querySelectorAll('[data-page]')) {
      tab.classList.toggle('active', tab.dataset.page === 'discover');
      $(tab.dataset.page).hidden = tab.dataset.page !== 'discover';
    }
    history.replaceState(null, '', location.pathname);
    home();
  }
  window.addEventListener('hashchange', readInvite);
  readInvite();
  return { stop, cartOffers, refresh };
}
