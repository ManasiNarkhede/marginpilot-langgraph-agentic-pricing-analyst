import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// In development the API runs on :8000; /api is proxied there so the browser needs no CORS.
// 127.0.0.1 rather than localhost: Node may resolve localhost to IPv6 while uvicorn listens on IPv4.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      "/api": { target: "http://127.0.0.1:8000", rewrite: (path) => path.replace(/^\/api/, "") },
    },
  },
});
