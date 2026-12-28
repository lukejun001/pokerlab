// Loaded before PokerTH's web page server (node -r pokerth_gate.cjs proxy.js), which stays as it was published.
// 1. It listens on this computer only. 2. It answers nobody without the table's key: opening the link that
// carries the key leaves a cookie, and every later request is checked against that.
"use strict";
const http = require("http"), net = require("net"), { timingSafeEqual } = require("crypto");
const KEY = Buffer.from(process.env.TABLE_KEY || "");
if (KEY.length < 12) throw new Error("TABLE_KEY is missing");

process.stdin.resume().on("end", () => process.exit(0)).on("error", () => process.exit(0));  // end with the host program

const listen = net.Server.prototype.listen;
net.Server.prototype.listen = function (port, ...rest) {
  return typeof port === "number" && typeof rest[0] !== "string"
    ? listen.call(this, port, "127.0.0.1", ...rest) : listen.call(this, port, ...rest);
};

const right = text => { const b = Buffer.from(text || ""); return b.length === KEY.length && timingSafeEqual(b, KEY); };
const emit = http.Server.prototype.emit;
http.Server.prototype.emit = function (event, request, response, ...more) {
  if (event !== "request" && event !== "upgrade") return emit.call(this, event, request, response, ...more);
  const url = new URL(request.url, "http://table"), key = url.searchParams.get("key");
  if (event === "request" && key !== null && right(key)) {
    url.searchParams.delete("key");  // the browser keeps the part after "#", which names the table
    response.writeHead(302, { Location: url.pathname + url.search, "Cache-Control": "no-store", "Referrer-Policy": "no-referrer",
      "Set-Cookie": `table=${KEY}; Path=/; HttpOnly; SameSite=Lax; Max-Age=86400` });
    response.end();
    return true;
  }
  const cookies = (request.headers.cookie || "").split(";").map(c => c.trim());
  if (cookies.some(c => c.startsWith("table=") && right(c.slice(6)))) return emit.call(this, event, request, response, ...more);
  if (event === "upgrade") { response.on("error", () => {}).destroy(); return true; }
  response.writeHead(403, { "Content-Type": "text/plain; charset=utf-8", "Cache-Control": "no-store" });
  response.end("This link is missing the table's key, or the table was reopened. Ask the host for the full link.");
  return true;
};
