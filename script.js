// Phishing URL detector: logistic regression trained offline (train.py) on 450k real URLs.
// The learned weights live in model.js. This file extracts the same features and predicts.

const KEYWORDS = ["login", "signin", "verify", "secure", "update", "account", "free", "claim", "confirm",
  "kyc", "password", "lucky", "winner", "refund", "unlock", "bank", "paypal", "webscr", "ebay", "suspend"];
const BAD_TLD = /\.(xyz|top|tk|club|info|ru|ml|ga|cf|gq|work|click|link|pw|cc|biz)$/;
const SHORT = new Set(["bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly", "cutt.ly", "rb.gy"]);
const IP = /^[0-9]{1,3}(\.[0-9]{1,3}){3}$/;
const FILE = /\.(php|exe|zip|scr|apk|html?|asp|aspx|jsp)(\?|$|\/)/;
const count = (s, re) => (s.match(re) || []).length;

function features(url) {
  const u = url.trim().toLowerCase();
  const rest = u.replace(/^https?:\/\//, "");
  const host = rest.split(/[\/?#]/)[0];
  const hostname = host.split("@").pop().split(":")[0];
  const path = rest.slice(host.length);
  const n = Math.max(u.length, 1);
  const kw = KEYWORDS.filter(k => u.includes(k)).length;
  return [
    Math.log1p(u.length), Math.log1p(hostname.length), Math.log1p(path.length),
    count(hostname, /\./g), count(hostname, /-/g),
    count(u, /[0-9]/g) / n, count(hostname, /[0-9]/g),
    u.includes("@") ? 1 : 0, IP.test(hostname) ? 1 : 0, u.startsWith("https") ? 1 : 0,
    count(path, /\//g), count(u, /[?&=]/g), count(u, /%/g),
    kw, BAD_TLD.test(hostname) ? 1 : 0,
    /:[0-9]+$/.test(host) ? 1 : 0, path.includes("//") ? 1 : 0, FILE.test(path) ? 1 : 0,
    hostname.startsWith("www.") ? 1 : 0, (path === "" || path === "/") ? 1 : 0, count(path, /\./g),
    SHORT.has(hostname) ? 1 : 0, path.includes("http") ? 1 : 0
  ];
}

const sigmoid = z => 1 / (1 + Math.exp(-z));

// Words in the domain ("h:") and path ("p:") are hashed into buckets, same as train.py
function fnv(s) {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619) >>> 0; }
  return h >>> 0;
}

function tokenBuckets(url) {
  const u = url.trim().toLowerCase();
  const rest = u.replace(/^https?:\/\//, "");
  const host = rest.split(/[\/?#]/)[0];
  const hostname = host.split("@").pop().split(":")[0];
  const path = rest.slice(host.length);
  const out = new Set();
  [["h:", hostname], ["p:", path]].forEach(([pre, part]) => {
    part.split(/[^a-z0-9]+/).forEach(t => {
      if (t.length >= 2 && t.length <= 25) out.add(fnv(pre + t) % MODEL.nb);
    });
  });
  return [...out];
}

function score(url) {
  const x = features(url);
  const z = x.map((v, i) => (v - MODEL.mu[i]) / MODEL.sd[i]);
  const contrib = z.map((v, i) => v * MODEL.w[i]);
  const words = tokenBuckets(url).reduce((s, k) => s + MODEL.tok[k], 0);
  const p = sigmoid(contrib.reduce((a, c) => a + c, 0) + words + MODEL.b);
  return { p, contrib, words, x };
}

// ---------- UI ----------
const $ = id => document.getElementById(id);

function check() {
  const url = $("url").value.trim();
  if (!url) return;
  const { p, contrib, words } = score(url);
  const bad = p >= 0.5;

  $("result").classList.remove("hidden");
  $("verdict").textContent = bad ? "Looks like PHISHING" : "Looks SAFE";
  $("verdict").className = bad ? "danger" : "safe";
  $("prob").textContent = `Phishing probability: ${(p * 100).toFixed(1)}%`;
  $("bar").style.width = (p * 100) + "%";
  $("bar").style.background = bad ? "#c0392b" : "#1b8a3a";

  const top = contrib.map((c, i) => ({ name: MODEL.names[i], c }))
    .concat([{ name: "Words used in the domain and path", c: words }])
    .filter(o => Math.abs(o.c) > 0.15)
    .sort((a, b) => Math.abs(b.c) - Math.abs(a.c)).slice(0, 5);
  const ul = $("reasons");
  ul.innerHTML = "";
  if (!top.length) ul.innerHTML = "<li>No strong signals found.</li>";
  top.forEach(o => {
    const li = document.createElement("li");
    li.className = o.c > 0 ? "up" : "down";
    li.textContent = `${o.name}: ${o.c > 0 ? "raises" : "lowers"} suspicion (${o.c > 0 ? "+" : ""}${o.c.toFixed(2)})`;
    ul.appendChild(li);
  });
}

const m = MODEL.metrics;
$("model-info").innerHTML =
  `Trained on a real dataset of ${m.total.toLocaleString()} URLs (${m.train.toLocaleString()} train / ${m.test.toLocaleString()} test).<br>` +
  `<b>Test accuracy: ${(m.test_acc * 100).toFixed(1)}%</b> | Precision: ${(m.precision * 100).toFixed(1)}% | ` +
  `Recall: ${(m.recall * 100).toFixed(1)}% | F1: ${(m.f1 * 100).toFixed(1)}%<br>` +
  `Confusion matrix (test): TP=${m.TP}, TN=${m.TN}, FP=${m.FP}, FN=${m.FN}`;

$("check").onclick = check;
$("url").addEventListener("keydown", e => { if (e.key === "Enter") check(); });
document.querySelectorAll(".examples a").forEach(a => a.onclick = e => {
  e.preventDefault();
  $("url").value = a.dataset.u;
  check();
});
