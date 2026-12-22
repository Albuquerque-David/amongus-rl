import React, {useEffect, useState} from 'react';
import {setStarsOn, starsOn} from '../Starfield/pref';
import styles from './styles.module.css';

/** Navbar button next to the light/dark switch: turns the animated starfield background on or off. */
export default function StarsToggle() {
  const [on, setOn] = useState(true);
  useEffect(() => {
    const refresh = () => setOn(starsOn());
    refresh();
    window.addEventListener('aurl-stars', refresh);
    return () => window.removeEventListener('aurl-stars', refresh);
  }, []);
  const label = on ? 'Turn the animated background off' : 'Turn the animated background on';
  return (
    <button type="button" className={`${styles.toggle} ${on ? '' : styles.off}`} aria-pressed={on} aria-label={label} title={label} onClick={() => setStarsOn(!on)}>
      <svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true">
        <path d="M12 3l1.9 5.6L19.5 10l-5.6 1.9L12 17.5l-1.9-5.6L4.5 10l5.6-1.4z" fill="currentColor" />
        <path d="M18.5 15l.8 2.2 2.2.8-2.2.8-.8 2.2-.8-2.2-2.2-.8 2.2-.8z" fill="currentColor" />
      </svg>
    </button>
  );
}
