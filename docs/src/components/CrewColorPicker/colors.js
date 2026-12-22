/**
 * The crewmate colours of Among Us (name, body colour, shadow colour), used as the site's accent. Red is the default.
 *
 * Some game colours are too light for text on white (Yellow, White, Banana...) or too dark on the dark theme (Black, Maroon...).
 * So the main button uses the game colour as it is, with black or white text, and links use a version of the colour that keeps a
 * contrast of at least 4.5:1 with the page background (WCAG AA): the colour itself, else its game shadow, else the colour mixed
 * towards black (light theme) or white (dark theme) until it is readable.
 */

import {CREW_SVG, CREW_VIEWBOX} from '../Logo/mark';

export const CREW_COLORS = [
  {name: 'Red', body: '#D71E22', shadow: '#7A0838'},
  {name: 'Blue', body: '#1D3CE9', shadow: '#09158E'},
  {name: 'Green', body: '#1B913E', shadow: '#0A4D2E'},
  {name: 'Pink', body: '#FF63D4', shadow: '#AC2BAE'},
  {name: 'Orange', body: '#FF8D1C', shadow: '#B43E15'},
  {name: 'Yellow', body: '#F6F657', shadow: '#C38822'},
  {name: 'Black', body: '#4A565E', shadow: '#1E1F26'},
  {name: 'White', body: '#E9F7FF', shadow: '#8495C0'},
  {name: 'Purple', body: '#783DD2', shadow: '#3B177C'},
  {name: 'Brown', body: '#80582D', shadow: '#5E2615'},
  {name: 'Cyan', body: '#44FFF7', shadow: '#24A9BF'},
  {name: 'Lime', body: '#5BFF4B', shadow: '#15A842'},
  {name: 'Maroon', body: '#6C2B3D', shadow: '#410F1A'},
  {name: 'Rose', body: '#FFD6EC', shadow: '#DE92B3'},
  {name: 'Banana', body: '#FFFFBE', shadow: '#D2BC89'},
  {name: 'Gray', body: '#8397A7', shadow: '#465664'},
  {name: 'Tan', body: '#9F9989', shadow: '#51413E'},
  {name: 'Coral', body: '#EC7578', shadow: '#B44362'},
];

export const DEFAULT_COLOR = 'Red';
export const STORAGE_KEY = 'amongus-rl-crew-color';

// page backgrounds of the two themes (see src/css/custom.css)
const BACKGROUND = {light: '#ffffff', dark: '#111113'};

const toRgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
const toHex = (rgb) => '#' + rgb.map((v) => Math.round(Math.min(255, Math.max(0, v))).toString(16).padStart(2, '0')).join('');
const mix = (hex, towards, t) => {
  const a = toRgb(hex);
  const b = toRgb(towards);
  return toHex(a.map((v, i) => v + (b[i] - v) * t));
};
const luminance = (hex) => {
  const [r, g, b] = toRgb(hex).map((v) => {
    const c = v / 255;
    return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
};
const contrast = (a, b) => {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
};

/** The readable text (link) version of a crew colour on the given theme. */
function readable(color, theme) {
  const bg = BACKGROUND[theme];
  const candidates = theme === 'light' ? [color.body, color.shadow] : [color.body];
  const ok = candidates.find((c) => contrast(c, bg) >= 4.5);
  if (ok) return ok;
  const start = theme === 'light' ? color.shadow : color.body;
  const towards = theme === 'light' ? '#000000' : '#ffffff';
  for (let t = 0.05; t <= 1; t += 0.05) {
    const c = mix(start, towards, t);
    if (contrast(c, bg) >= 4.5) return c;
  }
  return towards;
}

/** Sets the accent CSS variables for a crew colour on the current theme. */
export function applyCrewColor(name) {
  if (typeof document === 'undefined') return;
  const color = CREW_COLORS.find((c) => c.name === name) || CREW_COLORS.find((c) => c.name === DEFAULT_COLOR);
  const root = document.documentElement;
  const theme = root.getAttribute('data-theme') === 'dark' ? 'dark' : 'light';
  const link = readable(color, theme);
  const darker = theme === 'light' ? '#000000' : '#ffffff';
  const lighter = theme === 'light' ? '#ffffff' : '#000000';
  const vars = {
    '--ifm-color-primary': link,
    '--ifm-color-primary-dark': mix(link, darker, 0.1),
    '--ifm-color-primary-darker': mix(link, darker, 0.15),
    '--ifm-color-primary-darkest': mix(link, darker, 0.3),
    '--ifm-color-primary-light': mix(link, lighter, 0.1),
    '--ifm-color-primary-lighter': mix(link, lighter, 0.15),
    '--ifm-color-primary-lightest': mix(link, lighter, 0.3),
    '--aurl-accent-fill': color.body,
    '--aurl-accent-shadow': color.shadow,
    '--aurl-on-accent': contrast(color.body, '#000000') >= contrast(color.body, '#ffffff') ? '#111113' : '#ffffff',
  };
  for (const [k, v] of Object.entries(vars)) root.style.setProperty(k, v);
  root.setAttribute('data-crew-color', color.name);
  // the browser tab's icon (the crewmate) takes the colour too
  // our own <link rel="icon">, added last so the browser prefers it (the site's head manager keeps rewriting its own icon link)
  let icon = document.getElementById('aurl-favicon');
  if (!icon) {
    icon = document.createElement('link');
    icon.id = 'aurl-favicon';
    icon.rel = 'icon';
    icon.type = 'image/svg+xml';
    document.head.appendChild(icon);
  }
  {
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="${CREW_VIEWBOX}" fill="none">${CREW_SVG.replaceAll('var(--aurl-accent-fill, #D71E22)', color.body).replaceAll('var(--aurl-accent-shadow, #7A0838)', color.shadow)}</svg>`;
    icon.href = `data:image/svg+xml,${encodeURIComponent(svg)}`;
  }
}

export function savedCrewColor() {
  try {
    return window.localStorage.getItem(STORAGE_KEY) || DEFAULT_COLOR;
  } catch {
    return DEFAULT_COLOR;
  }
}

export function saveCrewColor(name) {
  try {
    window.localStorage.setItem(STORAGE_KEY, name);
  } catch {
    // private mode or storage disabled: the choice lasts for this page only
  }
  window.dispatchEvent(new Event('aurl-egg'));
}
