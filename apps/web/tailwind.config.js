/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  safelist: ["text-moss", "text-ochre", "text-ember"],
  theme: {
    extend: {
      fontFamily: {
        display: ['"Fraunces Variable"', "Georgia", "serif"],
        sans: ['"IBM Plex Sans"', "system-ui", "sans-serif"],
        mono: ['"IBM Plex Mono"', "ui-monospace", "monospace"],
      },
      colors: {
        paper: { DEFAULT: "#f1ece2", deep: "#e7e0d2", edge: "#d9d0bf" },
        ink: { DEFAULT: "#141310", soft: "#4d4a43", faint: "#8a857a" },
        ember: { DEFAULT: "#e5481f", deep: "#b8330f", wash: "#f6d9cc" },
        moss: { DEFAULT: "#2e5d45", wash: "#d7e3d6" },
        ochre: { DEFAULT: "#b9821c", wash: "#f0e0bd" },
        sound: { DEFAULT: "#22384f" },
      },
      letterSpacing: { label: "0.14em" },
    },
  },
  plugins: [],
};
