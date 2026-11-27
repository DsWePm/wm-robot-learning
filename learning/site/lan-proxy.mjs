/** 在 Windows 上把指定局域网地址的只读请求转发给 WSL 学习网站，限制来源子网。 */
import { createServer, request } from "node:http";
import { BlockList, isIPv4 } from "node:net";

const [address, prefix] = process.argv.slice(2);
if (!isIPv4(address) || !/^([1-9]|[12]\d|3[0-2])$/.test(prefix)) {
  throw new Error("Usage: node lan-proxy.mjs <LAN IPv4 address> <network prefix>");
}

const listenPort = 8786;
const backendPort = 8767;
const localNetwork = new BlockList();
localNetwork.addSubnet(address, Number(prefix));

/** 校验来源和方法，转发只读请求并处理上游错误与断开。 */
const server = createServer((incoming, outgoing) => {
  if (!localNetwork.check(incoming.socket.remoteAddress)) {
    outgoing.writeHead(403).end();
    return;
  }
  if (incoming.method !== "GET" && incoming.method !== "HEAD") {
    outgoing.writeHead(405, { Allow: "GET, HEAD" }).end();
    return;
  }

  const backend = request({
    hostname: "127.0.0.1",
    port: backendPort,
    method: incoming.method,
    path: incoming.url,
    headers: { host: incoming.headers.host ?? "" },
    timeout: 15_000,
  }, (upstream) => {
    const headers = { ...upstream.headers };
    delete headers.connection;
    delete headers["transfer-encoding"];
    outgoing.writeHead(upstream.statusCode, headers);
    upstream.on("error", () => outgoing.destroy());
    upstream.pipe(outgoing);
  });

  backend.on("timeout", () => backend.destroy(new Error("WSL site timed out")));
  backend.on("error", () => {
    if (outgoing.headersSent) {
      outgoing.destroy();
      return;
    }
    outgoing.writeHead(502, { "Content-Type": "text/plain; charset=utf-8" });
    outgoing.end("WSL 学习站点暂不可用。");
  });
  outgoing.on("close", () => backend.destroy());
  backend.end();
});

server.listen(listenPort, address, () => console.log(`Learning site: http://${address}:${listenPort}/`));
