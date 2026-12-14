import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const target = process.env.EEG_API_URL ?? "https://eeg.tail.sargun.ca";

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      "/v1": {
        target,
        changeOrigin: true,
        configure: (proxy) => proxy.on("proxyReq", (req) => req.getHeader("origin") && req.setHeader("origin", target)),
      },
    },
  },
});
