import { useState, useEffect, useCallback } from "react";

interface ServerConfig {
  server_ip: string;
  server_port: number;
}

const STORAGE_KEY = "personaplex_server_config";
const API_URL = "/api/personaplex-config";

function getCached(): ServerConfig {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) return JSON.parse(raw);
  } catch { }
  return { server_ip: "192.168.0.194", server_port: 8080 };
}

export function useServerConfig() {
  const [config, setConfig] = useState<ServerConfig>(getCached);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetch(API_URL)
      .then((r) => r.json())
      .then((data: ServerConfig) => {
        setConfig(data);
        localStorage.setItem(STORAGE_KEY, JSON.stringify(data));
      })
      .catch(() => { });
  }, []);

  const saveConfig = useCallback(async (newConfig: ServerConfig) => {
    setSaving(true);
    setError(null);
    try {
      const res = await fetch(API_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(newConfig),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({ error: "Save failed" }));
        throw new Error(body.error || "Save failed");
      }
      const saved: ServerConfig = await res.json();
      setConfig(saved);
      localStorage.setItem(STORAGE_KEY, JSON.stringify(saved));
    } catch (e: any) {
      setError(e.message);
    } finally {
      setSaving(false);
    }
  }, []);

  const connectBackend = useCallback(async (voice: string, prompt: string) => {
    try {
      await fetch("/personaplex/connect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ip: config.server_ip,
          port: config.server_port,
          voice,
          prompt
        })
      });
    } catch (e) {
      console.error("Backend connect failed:", e);
    }
  }, [config]);

  const disconnectBackend = useCallback(async () => {
    try {
      await fetch("/personaplex/disconnect", { method: "POST" });
    } catch (e) {
      console.error("Backend disconnect failed:", e);
    }
  }, []);

  const workerAddr = `${config.server_ip}:${config.server_port}`;

  return { config, saveConfig, saving, error, workerAddr, connectBackend, disconnectBackend };
}
