// Adds the crew colour picker and the starfield switch as navbar item types (`custom-crewColor`, `custom-starsToggle`, see docusaurus.config.js).
import ComponentTypes from '@theme-original/NavbarItem/ComponentTypes';
import CrewColorPicker from '@site/src/components/CrewColorPicker';
import StarsToggle from '@site/src/components/StarsToggle';

export default {
  ...ComponentTypes,
  'custom-crewColor': CrewColorPicker,
  'custom-starsToggle': StarsToggle,
};
