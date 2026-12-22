"""ASL fingerspelling tutor. Run: streamlit run tutor.py"""
import streamlit as st

HTML = """
<div class="t">
  <input id="word" maxlength="12" placeholder="Type a word, e.g. BABY"> <button id="spell">Spell it</button>
  <div id="letters"></div>
  <div id="note">Letters available: A B C D F I L O U V W Y</div>
  <div class="row">
    <canvas id="view" width="640" height="480"></canvas>
    <div class="side">
      <h2>Sign the letter <b id="letter"></b></h2>
      <img id="ref" hidden>
      <div id="credit" hidden>Reference images: Wikimedia Commons</div>
      <p id="desc"></p>
    </div>
  </div>
  <div id="hint">Loading camera and hand model...</div>
  <div id="report"></div>
  <button id="mix" hidden>Drill my mix-up</button>
  <button id="skip">Skip</button>
</div>
"""

CSS = """
.t{max-width:980px;margin:auto;text-align:center}
.row{display:flex;flex-wrap:wrap;gap:16px;align-items:flex-start;margin-top:8px}
.side{flex:1 1 220px}
.t canvas{flex:3 1 420px;min-width:0;width:100%;border-radius:12px;background:#222}
#letter{font-size:1.6em;color:#ff7800}
#hint{font-size:1.25em;min-height:3em;padding:8px}
#report{white-space:pre-line;margin-bottom:8px}
#ref{height:220px;max-width:100%;background:#fff;border-radius:12px;padding:8px;margin-bottom:4px}
#ref[hidden]{display:none}
#credit{font-size:.75em;opacity:.6}
#mix[hidden]{display:none}
.t button,.t input{padding:8px 16px;font-size:1em}
#letters{font-size:2em;letter-spacing:.3em;margin-top:8px}
#letters .now{color:#ff7800;text-decoration:underline}
#letters .done{color:#2e9e4f}
#note{font-size:.9em;opacity:.8}
"""

JS = r"""
import {FilesetResolver, HandLandmarker} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

export default function ({parentElement}) {
  const $ = id => parentElement.querySelector("#" + id);
  const canvas = $("view"), ctx = canvas.getContext("2d");
  const video = document.createElement("video");
  video.muted = true; video.playsInline = true;

  // Geometry on 3D world landmarks, scaled by palm length
  let p;
  const sub = (a, b) => [p[a].x-p[b].x, p[a].y-p[b].y, p[a].z-p[b].z];
  const d = (a, b) => Math.hypot(...sub(a, b)) / Math.hypot(...sub(0, 9));
  const between = (u, v) => Math.acos(Math.max(-1, Math.min(1,
    (u[0]*v[0]+u[1]*v[1]+u[2]*v[2]) / (Math.hypot(...u)*Math.hypot(...v))))) * 180/Math.PI;
  const bend = f => between(sub(f[0], f[1]), sub(f[2], f[1]));   // 180 = straight
  const F = {index:[5,6,8], middle:[9,10,12], ring:[13,14,16], pinky:[17,18,20]};
  const ALL = Object.keys(F);
  const up = n => [() => bend(F[n]) > 155, `Straighten your ${n} finger`];
  const down = n => [() => bend(F[n]) < 120, `Fold your ${n} finger into your palm`];
  const curve = n => [() => bend(F[n]) > 90 && bend(F[n]) < 165, `Curve your ${n} finger gently`];
  // D and L: accept either a fairly straight joint or a tip reaching well past the knuckle
  const indexOut = [() => bend(F.index) > 140 || d(8,0) > d(6,0) * 1.2, "Straighten your index finger"];
  // distance from point c to the finger segment a-b, in palm lengths
  const gap = (c, a, b) => {
    const u = sub(b, a), v = sub(c, a);
    const t = Math.max(0, Math.min(1, (u[0]*v[0]+u[1]*v[1]+u[2]*v[2]) / Math.hypot(...u)**2));
    return Math.hypot(...v.map((x, i) => x - t*u[i])) / Math.hypot(...sub(0, 9));
  };
  const rule = (test, hint) => [test, hint];

  const SIGNS = {
    A: ["Fist, thumb resting beside the index finger", [...ALL.map(down),
        ...ALL.map(n => rule(() => d(F[n][2], F[n][0]) < 0.55, `Close your ${n} finger tightly into your fist`)),
        rule(() => gap(4,5,6) < 0.24 && bend([2,3,4]) > 135, "Press your thumb against the side of your index finger")]],
    B: ["Four fingers up and together, thumb across palm", [...ALL.map(up),
        ...[["index","middle",11], ["middle","ring",11], ["ring","pinky",15]].map(([x, y, max]) =>
          rule(() => between(sub(F[x][2], F[x][0]), sub(F[y][2], F[y][0])) < max, `Close the gap between your ${x} and ${y} fingers`)),
        rule(() => d(4,13) < 0.75, "Tuck your thumb across your palm")]],
    C: ["Curved hand shaped like a C", [...ALL.map(curve),
        // whole-finger curl: angle between the palm direction and the last finger segment
        ...ALL.map(n => rule(() => between(sub(F[n][0], 0), sub(F[n][2], F[n][1])) > 55, `Curve your ${n} finger more`)),
        rule(() => d(4,8) > 0.5, "Open the gap between thumb and index"),
        rule(() => d(4,8) < 1.4, "Bring thumb and index a little closer")]],
    D: ["Index up, thumb meets the middle finger", [indexOut,
        ...["middle","ring","pinky"].map(n => rule(() => bend(F[n]) < 145, `Curl your ${n} finger`)),
        rule(() => d(4,12) < 0.45, "Touch your thumb to your middle fingertip")]],
    F: ["Index and thumb form a circle, other three fingers up", [
        ...["middle","ring","pinky"].map(n => rule(() => bend(F[n]) > 140, `Straighten your ${n} finger`)),
        rule(() => d(4,8) < 0.45, "Touch your index fingertip to your thumb")]],
    U: ["Index and middle up and together", [indexOut, up("middle"), down("ring"), down("pinky"),
        rule(() => d(8,12) < 0.36, "Press your index and middle fingers together"),
        rule(() => d(4,14) < 0.8, "Hold your ring finger down with your thumb")]],
    I: ["Pinky up, everything else closed", [up("pinky"), ...["index","middle","ring"].map(down),
        rule(() => d(4,5) < 0.8 || d(4,10) < 0.7, "Tuck your thumb in")]],
    L: ["Index and thumb at a right angle", [indexOut, ...["middle","ring","pinky"].map(down),
        rule(() => d(4,5) > 0.7, "Stick your thumb out"),
        rule(() => { const a = between(sub(4,2), sub(8,5)); return a > 55 && a < 110; }, "Make a right angle between thumb and index")]],
    O: ["All fingertips meet the thumb in a circle", [
        rule(() => Math.min(d(4,8), d(4,12)) < 0.55, "Bring your fingertips to your thumb"),
        rule(() => d(4,16) < 0.85, "Curve your ring finger in towards your thumb"),
        rule(() => d(4,20) < 1.1, "Curve your pinky in towards your thumb"),
        rule(() => bend(F.index) > 80 && bend(F.middle) > 80, "Keep the circle open, not a tight fist")]],
    V: ["Index and middle up and apart", [up("index"), up("middle"), down("ring"), down("pinky"),
        rule(() => d(8,12) > 0.45, "Spread index and middle fingers apart"),
        rule(() => d(4,14) < 0.8, "Hold your ring finger down with your thumb")]],
    W: ["Three fingers up, thumb holds the pinky", [up("index"), up("middle"), up("ring"), down("pinky"),
        rule(() => d(4,20) < 0.7, "Bring your thumb to your pinky")]],
    Y: ["Thumb and pinky out, others folded", [
        rule(() => d(20,0) > d(18,0) * 1.1, "Stretch your pinky out"),
        ...["index","middle","ring"].map(n => rule(() => d(F[n][2],0) < d(F[n][1],0) * 1.15, `Fold your ${n} finger into your palm`)),
        rule(() => d(4,5) > 0.55 || d(4,17) > 1.2, "Stretch your thumb out wide")]],
  };

  // Which fingers a hint is about, so they can be drawn in red
  const CHAINS = {thumb:[1,2,3,4], index:[5,6,7,8], middle:[9,10,11,12], ring:[13,14,15,16], pinky:[17,18,19,20]};
  function fingersIn(h) {
    const pair = h.match(/(index|middle|ring) and (middle|ring|pinky)/);
    if (pair) return pair.slice(1);
    if (/your fingers|fingertips|circle/.test(h)) return ALL;
    return [h.match(/thumb|index|middle|ring|pinky/)?.[0]].filter(Boolean);
  }
  function drawHand(pts) {
    const red = new Set(bad.flatMap(n => CHAINS[n]));
    ctx.lineWidth = 6;
    Object.values(CHAINS).forEach(chain => {
      ctx.strokeStyle = red.has(chain[0]) ? "#ff2d2d" : "#fff";
      ctx.beginPath();
      chain.forEach((i, k) => ctx[k ? "lineTo" : "moveTo"](pts[i].x*640, pts[i].y*480));
      ctx.stroke();
    });
    pts.forEach((q, i) => {
      ctx.fillStyle = red.has(i) ? "#ff2d2d" : "#0f0";
      ctx.beginPath(); ctx.arc(q.x*640, q.y*480, red.has(i) ? 7 : 4, 0, 7); ctx.fill();
    });
  }
  let bad = [], shown = "";
  let slips = [], skipped = [], pair = "", lastGood = 0;   // mistakes in the current word
  function report() {
    const lines = slips.map(([letter, fingers]) => `${letter}: check your ${[...fingers].join(", ")}`);
    const count = {};
    slips.forEach(([, fingers]) => fingers.forEach(f => count[f] = (count[f] || 0) + 1));
    const top = Object.entries(count).sort((a, b) => b[1] - a[1])[0];
    if (top && top[1] > 1) lines.push(`Watch your ${top[0]}: it needed help on ${top[1]} letters.`);
    const mixed = {};
    slips.forEach(([letter, , others]) => others.forEach(o => mixed[o + letter] = (mixed[o + letter] || 0) + 1));
    const worst = Object.entries(mixed).sort((a, b) => b[1] - a[1]);
    worst.forEach(([[made, aim], n]) => lines.push(`You made ${made} when aiming for ${aim} (${n}x).`));
    pair = worst[0]?.[0] || "";
    $("mix").hidden = !pair;
    if (skipped.length) lines.push(`Skipped: ${skipped.join(", ")}`);
    return lines.length ? "Word report\n" + lines.join("\n") : "Word report\nNo corrections needed. Clean run!";
  }

  // Weakest letters come back first, in drills and in suggested words
  const rec = Object.fromEntries(Object.keys(SIGNS).map(k => [k, {seen:0, ok:0, secs:0}]));
  const WORDS = ["CAB","BAD","DAD","LAB","OWL","COW","DAY","BOY","COLD","WILD","BABY","VIOLA","CLAY","BOWL","FOAL","CLUB","LOUD","BUILD"];
  let cur = "", start = 0, held = 0, pause = 0, word = "", pos = 0, release = false;
  let asleep = false, skips = 0;
  const rate = r => r.seen ? r.ok / r.seen - (r.ok ? Math.min(r.secs / r.ok, 30) / 100 : 0) : -1;
  const weakest = () => Object.keys(SIGNS).filter(k => k !== cur)
    .sort((a, b) => rate(rec[a]) - rate(rec[b]) || rec[a].seen - rec[b].seen);
  function drawWord() {
    $("letters").innerHTML = [...word].map((c, i) =>
      `<span class="${i < pos ? "done" : i === pos ? "now" : ""}">${c}</span>`).join("");
  }
  function next() {
    const prev = cur;
    cur = word ? word[pos] : weakest()[0];
    release = cur === prev;   // double letters need the hand to change in between
    start = performance.now(); held = 0; bad = []; shown = "";
    $("letter").textContent = cur; $("desc").textContent = SIGNS[cur][0];
    showRef(cur);
    drawWord();
  }
  function finish(ok) {
    const r = rec[cur]; r.seen++;
    if (ok) { r.ok++; r.secs += (performance.now() - start) / 1000; }
    if (!word) return;
    if (!ok) { skips++; skipped.push(cur); }
    pos++; drawWord();
    if (pos === word.length) {
      const idea = WORDS.find(w => w !== word && w.includes(weakest()[0])) || "CAB";
      $("note").textContent = `Try ${idea} next, or press Practise letters.`;
      slips = slips.filter(Boolean);
      $("report").textContent = report();
      rest(skips ? `Finished ${word} with ${skips} skipped.` : `🎉 Success! You spelled ${word}!`);
    }
  }
  function wake() { asleep = false; $("skip").textContent = "Skip"; }
  function showRef(letter) {
    const img = $("ref");
    img.hidden = $("credit").hidden = !letter;
    if (!letter) return;
    img.alt = `ASL handshape for ${letter} (image did not load)`;
    img.src = `https://commons.wikimedia.org/wiki/Special:FilePath/Sign_language_${letter}.svg`;
  }
  function rest(message) {
    showRef("");
    asleep = true; pause = 0; word = "";
    $("letter").textContent = "-"; $("desc").textContent = "Tutor resting. Please enter a word to continue.";
    $("hint").textContent = message; $("skip").textContent = "Practise letters";
  }
  function spell() {
    const w = $("word").value.trim().toUpperCase();
    const missing = [...new Set([...w].filter(c => !SIGNS[c]))];
    if (!w || missing.length) {
      $("note").textContent = w ? `Not supported yet: ${missing.join(", ")}. Use A B C D F I L O U V W Y.` : "Type a word first.";
      return;
    }
    word = w; pos = 0; pause = 0; skips = 0; $("mix").hidden = true; slips = []; skipped = []; $("report").textContent = ""; wake(); $("note").textContent = `Spelling ${w}`;
    if (raf) { cur = ""; next(); }
  }
  $("spell").onclick = spell;
  $("mix").onclick = () => { $("word").value = pair + pair; spell(); };
  $("word").onkeydown = e => { if (e.key === "Enter") spell(); };
  $("skip").onclick = () => { if (!raf) return;
    pause = 0;
    if (asleep) { $("mix").hidden = true; $("report").textContent = ""; wake(); cur = ""; next(); return; }
    finish(false); if (!asleep) next(); };

  let model, stream, raf, last = -1, since = 0, stopped = false;
  function frame(now) {
    raf = requestAnimationFrame(frame);
    if (video.currentTime === last) return;
    last = video.currentTime;
    if (asleep) {   // no detection at all, just a resting screen
      ctx.fillStyle = "#16331f"; ctx.fillRect(0, 0, 640, 480);
      ctx.fillStyle = "#fff"; ctx.font = "bold 32px sans-serif"; ctx.textAlign = "center";
      ctx.fillText("Tutor resting", 320, 225);
      ctx.font = "22px sans-serif"; ctx.fillText("Please enter a word to continue", 320, 270);
      return;
    }
    const res = model.detectForVideo(video, now);
    ctx.save(); ctx.translate(640, 0); ctx.scale(-1, 1);
    ctx.drawImage(video, 0, 0, 640, 480);
    if (res.landmarks[0]?.length === 21) drawHand(res.landmarks[0]);
    ctx.restore();

    if (now < pause) return;
    if (pause) { pause = 0; next(); }
    p = res.worldLandmarks[0];
    if (!p) { held = 0; bad = []; shown = ""; release = false; $("hint").textContent = "Show one hand to the camera"; return; }
    const fail = SIGNS[cur][1].find(([test]) => !test());
    if (release) {
      if (!fail) { $("hint").textContent = `Relax your hand, then sign ${cur} again`; return; }
      release = false;
    }
    if (fail) {
      if (held && now - lastGood < 350) return;   // ignore a brief tracking flicker
      held = 0;
      const other = Object.keys(SIGNS).find(k => k !== cur && SIGNS[k][1].every(([test]) => test()));
      const h = fail[1], message = other ? `That looks like ${other}. For ${cur}: ${h}` : h;
      if (message !== shown) { shown = message; since = now; }
      else if (now - since > 700) {          // only show steady hints
        $("hint").textContent = message; bad = fingersIn(h);
        if (word) {
          let entry = slips[pos];
          entry ||= slips[pos] = [cur, new Set(), new Set()];
          if (other) entry[2].add(other);
          bad.forEach(f => entry[1].add(f));
        }
      }
    } else {
      held ||= now; lastGood = now; bad = []; shown = "";
      $("hint").textContent = "Good, hold it...";
      if (now - held > 1000) { finish(true); if (!asleep) { $("hint").textContent = `Correct! That is ${cur}.`; pause = now + 1500; } }
    }
  }

  (async () => {
    try {
      const files = await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
      model = await HandLandmarker.createFromOptions(files, {
        baseOptions: {modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"},
        runningMode: "VIDEO", numHands: 1});
      stream = await navigator.mediaDevices.getUserMedia({video: {width: 640, height: 480}});
      if (stopped) return stream.getTracks().forEach(t => t.stop());
      video.srcObject = stream; await video.play();
      if (word) next(); else rest("");
      raf = requestAnimationFrame(frame);
    } catch (e) { $("hint").textContent = "Could not start: " + e.message; }
  })();

  return () => { stopped = true; cancelAnimationFrame(raf); stream?.getTracks().forEach(t => t.stop()); };
}
"""

st.set_page_config(page_title="ASL Fingerspelling Tutor", page_icon="🤟", layout="wide")
st.title("🤟 ASL Fingerspelling Tutor")
st.caption("Practise 12 static letters with finger-by-finger feedback. Video stays in your browser. (build 18)")
st.components.v2.component("asl_tutor", html=HTML, css=CSS, js=JS)(key="tutor")
