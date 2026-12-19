// Keep the preview local until the shopper accepts the still.
export function setupSelfie(onAccept, upload) {
  const dialog = document.querySelector('#selfieDialog');
  const video = dialog.querySelector('video');
  const canvas = dialog.querySelector('canvas');
  const hint = dialog.querySelector('p');
  const snap = dialog.querySelector('#snap');
  const retake = dialog.querySelector('#retake');
  const confirm = dialog.querySelector('#confirmPhoto');
  const fallback = dialog.querySelector('#fallbackUpload');
  let request = 0;

  function stop() {
    request++;
    video.srcObject?.getTracks().forEach(track => track.stop());
    video.srcObject = null;
  }

  async function start() {
    stop();
    const id = request;
    canvas.hidden = confirm.hidden = retake.hidden = fallback.hidden = true;
    video.hidden = snap.hidden = false;
    snap.disabled = true;
    hint.textContent = 'Starting camera…';
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 960 } },
      });
      if (id !== request) return stream.getTracks().forEach(track => track.stop());
      video.srcObject = stream;
      await video.play();
      if (id !== request) return;
      hint.textContent = 'Look straight ahead in good light, without glasses.';
      snap.disabled = false;
    } catch {
      if (id !== request) return;
      stop();
      hint.textContent = 'Camera unavailable. Allow camera access and retry, or upload a photo.';
      video.hidden = snap.hidden = true;
      fallback.hidden = retake.hidden = false;
      retake.textContent = 'Retry camera';
    }
  }

  snap.onclick = () => {
    if (!video.videoWidth) return;
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d');
    ctx.setTransform(-1, 0, 0, 1, canvas.width, 0);
    ctx.drawImage(video, 0, 0);
    stop();
    video.hidden = snap.hidden = true;
    canvas.hidden = confirm.hidden = retake.hidden = false;
    confirm.disabled = false;
    retake.textContent = 'Retake';
    hint.textContent = 'Use this photo to get your frame picks. Your photo will be sent for fitting.';
    confirm.focus();
  };
  confirm.onclick = () => {
    const id = request;
    confirm.disabled = true;
    canvas.toBlob(blob => {
      if (request !== id || !dialog.open) return;
      confirm.disabled = false;
      if (!blob) { hint.textContent = 'Could not save this photo. Please retake it.'; return; }
      dialog.close();
      onAccept(blob);
    }, 'image/jpeg', 0.94);
  };
  retake.onclick = start;
  fallback.onclick = () => { dialog.close(); upload.click(); };
  dialog.querySelector('#closeCamera').onclick = () => dialog.close();
  dialog.onclose = () => { stop(); canvas.width = 0; };
  window.addEventListener('pagehide', () => dialog.close());
  document.querySelector('#selfieBtn').onclick = () => { dialog.showModal(); start(); };
}
