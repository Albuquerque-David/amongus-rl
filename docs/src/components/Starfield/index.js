import React from 'react';
import styles from './styles.module.css';

/** Stars drifting sideways behind the page, like the game's main menu: three layers, the nearer (bigger) stars faster.
 * The layers move with `transform` only (no repaint), so the page and the easter egg's pet stay smooth.
 * Where it shows is set in docusaurus.config.js (customFields.starfield: landing page, documentation pages). */
export default function Starfield() {
  return (
    <div className={styles.starfield} aria-hidden="true">
      <div className={`${styles.layer} ${styles.far}`} />
      <div className={`${styles.layer} ${styles.mid}`} />
      <div className={`${styles.layer} ${styles.near}`} />
    </div>
  );
}
