import React, {useEffect, useRef, useState} from 'react';
import {PET_VIEWBOX} from './mark';
import {chosenPet} from './egg';
import styles from './styles.module.css';

/** The easter egg's pet (the one chosen in the colour picker) follows the mouse pointer, facing where it walks. With reduced motion,
 * or without a mouse, it sits in the lower-left corner. The reader can switch it off in the colour picker. */
export default function Pet() {
  const [pet, setPet] = useState(null);
  const shown = pet !== null;
  const el = useRef(null);

  useEffect(() => {
    const refresh = () => setPet(chosenPet());
    refresh();
    window.addEventListener('aurl-egg', refresh);
    return () => window.removeEventListener('aurl-egg', refresh);
  }, []);

  useEffect(() => {
    if (!shown) return undefined;
    const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches || !window.matchMedia('(pointer: fine)').matches;
    if (still) return undefined;
    let tx = window.innerWidth / 2, ty = window.innerHeight - 60, x = tx, y = ty, face = 1, raf = 0;
    const onMove = (e) => {
      tx = e.clientX - 34;   // trails a little behind and below the pointer
      ty = e.clientY + 14;
    };
    const tick = () => {
      const dx = tx - x;
      x += dx * 0.08;
      y += (ty - y) * 0.08;
      if (Math.abs(dx) > 2) face = dx > 0 ? 1 : -1;
      const walking = Math.abs(dx) + Math.abs(ty - y) > 3;
      if (el.current) {
        el.current.style.transform = `translate(${x}px, ${y}px) scaleX(${face})`;
        el.current.dataset.walking = walking ? '1' : '0';
      }
      raf = requestAnimationFrame(tick);
    };
    window.addEventListener('mousemove', onMove);
    raf = requestAnimationFrame(tick);
    return () => {
      window.removeEventListener('mousemove', onMove);
      cancelAnimationFrame(raf);
    };
  }, [shown]);

  if (!shown) return null;
  return (
    <div ref={el} className={styles.pet} aria-hidden="true">
      <svg viewBox={PET_VIEWBOX} fill="none" dangerouslySetInnerHTML={{__html: pet.svg}} />
    </div>
  );
}
