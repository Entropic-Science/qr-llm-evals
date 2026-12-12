import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The libraries every page needs, in a file of their own. They change with a dependency update and not with the
// app, so a deploy of the app leaves this file's name, and a returning browser's copy of it, as they were.
const VENDOR = /[\/]node_modules[\/](react|react-dom|scheduler|zod|wouter|@tanstack[\/][^\/]+)[\/]/;

// Static SPA served as Cloudflare Workers static assets (spec D-3; wrangler.jsonc). The backend is a separate origin
// (evals-api.entropic.science); in dev, /api is proxied to the local backend.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: {
      "/api": { target: "http://127.0.0.1:8830", changeOrigin: true },
    },
  },
  // No source maps in the deployed build: the source is public in the repository, and a
  // map only adds bytes and a second copy of it on the site.
  build: {
    outDir: "dist",
    sourcemap: false,
    rollupOptions: { output: { manualChunks: (id) => (VENDOR.test(id) ? "vendor" : undefined) } },
  },
});
