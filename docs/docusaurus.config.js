// The documentation site (Docusaurus). In this folder: `npm ci`, then `npm start` (live preview) or `npm run build` (static site in build/).
// The address comes from the environment, so nothing in the repository names a user or a host (the CI sets them for GitHub Pages):
//   DOCS_URL       the site's origin, e.g. https://<owner>.github.io   (default http://localhost)
//   DOCS_BASE_URL  the path under it, e.g. /amongus-rl/                (default /)
//   REPO_URL       the repository, for the GitHub link in the navbar   (optional)
import {themes as prismThemes} from 'prism-react-renderer';

const repoUrl = process.env.REPO_URL || '';

/** @type {import('@docusaurus/types').Config} */
const config = {
  title: 'amongus-rl',
  tagline: 'A reinforcement-learning environment where the game is the real Among Us',
  url: process.env.DOCS_URL || 'http://localhost',
  baseUrl: process.env.DOCS_BASE_URL || '/',
  future: {v4: true},
  onBrokenLinks: 'throw',
  onBrokenAnchors: 'throw',
  markdown: {
    mermaid: true, // ```mermaid code blocks become diagrams (GitHub draws them too)
    format: 'detect', // .md files are plain CommonMark (the generated reference has braces and angle brackets MDX would parse)
    hooks: {onBrokenMarkdownLinks: 'throw'},
  },
  i18n: {defaultLocale: 'en', locales: ['en']},
  themes: ['@docusaurus/theme-mermaid'],
  clientModules: ['./src/clientModules/crewColor.js'],
  favicon: 'img/favicon.svg',
  // easterEgg: hold the emergency button in the logo for this long; starfield: where the drifting-stars background shows (set docs to false to keep it on the landing page only)
  customFields: {easterEgg: {holdSeconds: 1}, starfield: {landing: true, docs: true}},
  presets: [
    [
      'classic',
      /** @type {import('@docusaurus/preset-classic').Options} */
      ({
        docs: {path: 'content', routeBasePath: '/', sidebarPath: './sidebars.js'},
        blog: false,
        pages: {}, // src/pages/index.js is the landing page
        theme: {customCss: './src/css/custom.css'},
      }),
    ],
  ],
  themeConfig:
    /** @type {import('@docusaurus/preset-classic').ThemeConfig} */
    ({
      colorMode: {respectPrefersColorScheme: true},
      image: 'media/trained-agent.webp',
      navbar: {
        title: 'amongus-rl',
        items: [
          {type: 'doc', docId: 'intro', label: 'Docs', position: 'left'},
          {type: 'doc', docId: 'getting-started/installation', label: 'Get started', position: 'left'},
          {type: 'doc', docId: 'training/examples', label: 'Training', position: 'left'},
          ...(repoUrl ? [{href: repoUrl, label: 'GitHub', position: 'right'}] : []),
          {type: 'custom-crewColor', position: 'right'},
          {type: 'custom-starsToggle', position: 'right'},
        ],
      },
      mermaid: {
        theme: {light: 'neutral', dark: 'dark'},
        options: {fontFamily: "'Atkinson Hyperlegible Next', system-ui, sans-serif", sequence: {mirrorActors: false}},
      },
      footer: {
        style: 'dark',
        copyright:
          'This mod is not affiliated with Among Us or Innersloth LLC, and the content contained therein is not endorsed or otherwise sponsored by Innersloth LLC. ' +
          'Portions of the materials contained herein are property of Innersloth LLC. © Innersloth LLC.',
      },
      prism: {
        theme: prismThemes.github,
        darkTheme: prismThemes.nightOwl,
        additionalLanguages: ['bash', 'csharp', 'toml', 'ini'],
      },
    }),
};

export default config;
