import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { VitePWA } from "vite-plugin-pwa";

export default defineConfig({
  plugins: [
    react(),
    VitePWA({
      registerType: "autoUpdate",
      includeAssets: ["manifest.webmanifest", "models/*", "samples/*"],
      manifest: {
        name: "OcuSense — AI Anaemia Screening (HemoLens)",
        short_name: "OcuSense",
        description: "Standalone on-device conjunctiva haemoglobin estimation & anaemia screening (SDG 3).",
        theme_color: "#0e4e71",
        background_color: "#f4f8fb",
        display: "standalone",
        start_url: "/",
        icons: [],
      },
      workbox: {
        maximumFileSizeToCacheInBytes: 5 * 1024 * 1024,
        globPatterns: ["**/*.{js,css,html,svg,png,jpg,woff2,json,bin}"],
      },
    }),
  ],
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
      },
    },
  },
});
