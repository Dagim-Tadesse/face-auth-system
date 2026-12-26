import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{js,ts,jsx,tsx,mdx}"],
  theme: {
    extend: {
      colors: {
        canvas: "#070b14",
        surface: "#0e1526",
        panel: "#131d33",
        border: "#22304f",
        accent: "#38bdf8",
        emeraldGate: "#10b981",
      },
    },
  },
  plugins: [],
};

export default config;
