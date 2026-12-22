import React, {useEffect, useMemo, useState} from 'react';
import {createPortal} from 'react-dom';
import {CREW_SVG, CREW_VIEWBOX, HATS, PETS} from './mark';
import {savedCrewColor} from '../CrewColorPicker/colors';
import {eject} from './egg';
import styles from './styles.module.css';

/** A crewmate drifts across space, spinning, while the text types itself; then everything fades away. Click or Esc closes it early. */
export default function EjectOverlay({onDone}) {
  // the reader's colour is ejected; the game (egg.js) says whether it was the impostor
  const result = useMemo(() => eject(savedCrewColor()), []);
  const line = result.impostor ? `${result.name} was The Impostor.` : `${result.name} was not The Impostor.`;
  const sub = result.impostor
    ? `Found in ${result.tries} ejection${result.tries === 1 ? '' : 's'}.${result.wins <= HATS.length ? ` Unlocked: the ${HATS[result.wins - 1].name.toLowerCase()} hat and a pet (${PETS[result.wins - 1].name.toLowerCase()}).` : ''}`
    : '1 Impostor remains.';
  const reduced = typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const [typed, setTyped] = useState(reduced ? line.length : 0);
  const [leaving, setLeaving] = useState(false);

  useEffect(() => {
    const timers = [];
    if (!reduced) {
      for (let i = 1; i <= line.length; i += 1) timers.push(setTimeout(() => setTyped(i), 1100 + i * 55));
    }
    const total = (reduced ? 2600 : 1100 + line.length * 55 + 1800) + (result.impostor ? 2200 : 600);
    timers.push(setTimeout(() => setLeaving(true), total));
    timers.push(setTimeout(onDone, total + 450));
    const onKey = (e) => e.key === 'Escape' && onDone();
    window.addEventListener('keydown', onKey);
    return () => {
      timers.forEach(clearTimeout);
      window.removeEventListener('keydown', onKey);
    };
  }, [line, onDone, reduced, result.impostor]);

  if (typeof document === 'undefined') return null;
  return createPortal(
    <div className={`${styles.overlay} ${leaving ? styles.leaving : ''}`} role="dialog" aria-label={`${line} ${sub}`} onClick={onDone}>
      {!reduced && (
        <div className={styles.ejected} aria-hidden="true">
          <svg viewBox={CREW_VIEWBOX} fill="none" dangerouslySetInnerHTML={{__html: CREW_SVG}} />
        </div>
      )}
      <div className={styles.text}>
        {result.impostor && typed >= line.length && <p className={styles.victory}>Victory</p>}
        <p className={styles.line}>
          {line.slice(0, typed)}
          <span className={styles.caret} aria-hidden="true">
            {typed < line.length ? '|' : ''}
          </span>
        </p>
        <p className={styles.sub} style={{opacity: typed >= line.length ? 1 : 0}}>
          {sub}
        </p>
      </div>
    </div>,
    document.body,
  );
}
