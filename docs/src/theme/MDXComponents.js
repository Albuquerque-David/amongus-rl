// Adds <video> to what pages can use. The .md pages are CommonMark, where raw HTML is allowed but not React components, and a raw
// src="/media/x.mp4" would miss the site's base path (e.g. /amongus-rl/ on GitHub Pages). This maps <video> and <source> to versions that
// add the base path to src and poster, so a page can write:
//   <video src="/media/trained-agent.mp4" poster="/media/trained-agent.webp" controls muted playsinline preload="none"></video>
// with the files in static/media/.
import React from 'react';
import MDXComponents from '@theme-original/MDXComponents';
import useBaseUrl from '@docusaurus/useBaseUrl';

function useSiteUrl(url) {
  const resolved = useBaseUrl(url || '');
  return url ? resolved : undefined;
}

function Video({src, poster, ...props}) {
  return <video src={useSiteUrl(src)} poster={useSiteUrl(poster)} {...props} />;
}

function Source({src, ...props}) {
  return <source src={useSiteUrl(src)} {...props} />;
}

export default {...MDXComponents, video: Video, source: Source};
