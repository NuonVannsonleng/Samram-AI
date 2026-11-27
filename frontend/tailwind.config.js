/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        brand: {
          50: "#effaf8", 100: "#d6f2ec", 200: "#aee4d9", 300: "#7dcfc1", 400: "#4bb3a5",
          500: "#2f978a", 600: "#227a70", 700: "#1f625b", 800: "#1d4f4a", 900: "#1b423e",
        },
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "Segoe UI", "Roboto", "Noto Sans Khmer", "sans-serif"],
      },
    },
  },
  plugins: [],
};
