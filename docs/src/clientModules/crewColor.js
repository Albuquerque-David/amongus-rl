// Applies the saved crew colour as soon as the site loads, and again whenever the light/dark theme changes
// (the readable link colour depends on the background).
import ExecutionEnvironment from '@docusaurus/ExecutionEnvironment';
import {applyCrewColor, savedCrewColor} from '../components/CrewColorPicker/colors';

if (ExecutionEnvironment.canUseDOM) {
  applyCrewColor(savedCrewColor());
  new MutationObserver(() => applyCrewColor(savedCrewColor())).observe(document.documentElement, {
    attributes: true,
    attributeFilter: ['data-theme'],
  });
}

// The site rebuilds the <head> (and so the tab icon) on navigation: apply the colour again after every route change.
export function onRouteDidUpdate() {
  if (ExecutionEnvironment.canUseDOM) applyCrewColor(savedCrewColor());
}
