import React, {useEffect, useRef, useState} from 'react';
import useDocusaurusContext from '@docusaurus/useDocusaurusContext';
import {BUTTON_BOX, MARK_SVG, MARK_SVG_IMPOSTOR, MARK_VIEWBOX} from './mark';
import {chosenHat, currentImpostor} from './egg';
import {savedCrewColor} from '../CrewColorPicker/colors';
import EjectOverlay from './EjectOverlay';
import styles from './styles.module.css';

/**
 * The project's mark. Easter egg: hold the emergency button (in the mark) for `easterEgg.holdSeconds` (docusaurus.config.js, customFields;
 * 1 s by default) while a ring fills around it, and a crewmate gets ejected. Releasing earlier cancels. Works with the mouse, touch and
 * the keyboard (hold Space or Enter on the focused button).
 */
export default function LogoMark({height = 32, className}) {
  const {siteConfig} = useDocusaurusContext();
  const hold = Math.max(0.2, Number(siteConfig.customFields?.easterEgg?.holdSeconds ?? 1));
  const [pressing, setPressing] = useState(false);
  const [ejecting, setEjecting] = useState(false);
  const [hat, setHat] = useState(null);
  const [impostor, setImpostor] = useState(false); // the reader's colour is this round's impostor: the logo's reward reads -1         // the hat chosen in the colour picker (by default the newest unlocked by the easter egg)
  const timer = useRef(null);

  useEffect(() => {
    const refresh = () => {
      setHat(chosenHat());
      setImpostor(savedCrewColor() === currentImpostor());
    };
    refresh();
    window.addEventListener('aurl-egg', refresh);
    return () => window.removeEventListener('aurl-egg', refresh);
  }, []);

  const start = (e) => {
    if (e) e.preventDefault();
    if (timer.current || ejecting) return;
    setPressing(true);
    timer.current = setTimeout(() => {
      timer.current = null;
      setPressing(false);
      setEjecting(true);
    }, hold * 1000);
  };
  const cancel = () => {
    if (timer.current) clearTimeout(timer.current);
    timer.current = null;
    setPressing(false);
  };
  useEffect(() => cancel, []);

  // with a hat, the drawing grows upwards: the view box starts higher, and the button's press area is measured in the taller box
  const [vx, vy, vw, vh] = MARK_VIEWBOX.split(' ').map(Number);
  const top = hat ? -15 : vy;
  const height2 = vh + (vy - top);
  const box = {
    left: `${BUTTON_BOX.left * 100}%`,
    top: `${((BUTTON_BOX.top * vh + vy - top) / height2) * 100}%`,
    width: `${BUTTON_BOX.width * 100}%`,
    height: `${((BUTTON_BOX.height * vh) / height2) * 100}%`,
  };
  return (
    <span className={`${styles.mark} ${className || ''}`} style={{height}}>
      <svg
        viewBox={`${vx} ${top} ${vw} ${height2}`}
        height={height}
        aria-hidden="true"
        fill="none"
        dangerouslySetInnerHTML={{__html: (impostor ? MARK_SVG_IMPOSTOR() : MARK_SVG) + (hat ? hat.svg : '')}}
      />
      <span
        role="button"
        tabIndex={0}
        aria-label="Emergency button: hold it"
        className={`${styles.button} ${pressing ? styles.pressing : ''}`}
        style={{...box, '--hold': `${hold}s`}}
        onPointerDown={start}
        onPointerUp={cancel}
        onPointerLeave={cancel}
        onPointerCancel={cancel}
        onContextMenu={(e) => e.preventDefault()}
        onClick={(e) => {
          e.preventDefault(); // the button is its own control: it does not follow the logo's link
          e.stopPropagation();
        }}
        onKeyDown={(e) => {
          if ((e.key === ' ' || e.key === 'Enter') && !e.repeat) start(e);
        }}
        onKeyUp={(e) => {
          if (e.key === ' ' || e.key === 'Enter') cancel();
        }}>
        <svg className={styles.ring} viewBox="0 0 40 40" aria-hidden="true">
          <circle cx="20" cy="20" r="18" pathLength="100" />
        </svg>
      </span>
      {ejecting && <EjectOverlay onDone={() => setEjecting(false)} />}
    </span>
  );
}
