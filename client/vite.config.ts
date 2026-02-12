import { ProxyOptions, defineConfig, loadEnv, Plugin } from "vite";
import topLevelAwait from "vite-plugin-top-level-await";
import fs from "fs";
import path from "path";

function personaplexConfigPlugin(): Plugin {
  // Config file lives alongside the Python worker
  const configPath = path.resolve(__dirname, "../../../personaplex_config.json");

  function readConfig() {
    try {
      return JSON.parse(fs.readFileSync(configPath, "utf-8"));
    } catch {
      return { server_ip: "192.168.0.194", server_port: 8080 };
    }
  }

  function writeConfig(data: { server_ip: string; server_port: number }) {
    fs.writeFileSync(configPath, JSON.stringify(data, null, 2) + "\n", "utf-8");
  }

  return {
    name: "personaplex-config",
    configureServer(server) {
      server.middlewares.use("/api/personaplex-config", (req, res) => {
        if (req.method === "GET") {
          res.setHeader("Content-Type", "application/json");
          res.end(JSON.stringify(readConfig()));
        } else if (req.method === "POST") {
          let body = "";
          req.on("data", (chunk: Buffer) => { body += chunk.toString(); });
          req.on("end", () => {
            try {
              const parsed = JSON.parse(body);
              const ip = String(parsed.server_ip || "").trim();
              const port = Number(parsed.server_port) || 8080;
              if (!ip) {
                res.statusCode = 400;
                res.end(JSON.stringify({ error: "server_ip is required" }));
                return;
              }
              const config = { server_ip: ip, server_port: port };
              writeConfig(config);
              res.setHeader("Content-Type", "application/json");
              res.end(JSON.stringify(config));
            } catch {
              res.statusCode = 400;
              res.end(JSON.stringify({ error: "Invalid JSON" }));
            }
          });
        } else {
          res.statusCode = 405;
          res.end();
        }
      });
    },
  };
}

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd());
  const proxyConf: Record<string, string | ProxyOptions> = env.VITE_QUEUE_API_URL ? {
    "/api": {
      target: env.VITE_QUEUE_API_URL,
      changeOrigin: true,
    },
  } : {};
  return {
    base: "/static/",
    server: {
      host: "0.0.0.0",
      https: {
        cert: "./cert.pem",
        key: "./key.pem",
      },
      proxy: {
        "/api": {
          target: env.VITE_QUEUE_API_URL || "https://192.168.0.194:8080",
          changeOrigin: true,
          ws: true,
          secure: false, // PC Brain uses self-signed certs
        },
        ...proxyConf,
      },
    },
    plugins: [
      personaplexConfigPlugin(),
      topLevelAwait({
        // The export name of top-level await promise for each chunk module
        promiseExportName: "__tla",
        // The function to generate import names of top-level await promise in each chunk module
        promiseImportName: i => `__tla_${i}`,
      }),
    ],
  };
});
