import React, {useEffect, useRef, useState} from 'react';
import {CREW_COLORS, applyCrewColor, saveCrewColor, savedCrewColor} from './colors';
import {chooseHat, choosePet, chosenHat, chosenPet, unlockedHats, unlockedPets} from '../Logo/egg';
import {CREW_SVG, CREW_VIEWBOX, PET_VIEWBOX} from '../Logo/mark';
import styles from './styles.module.css';

/** Navbar button next to the light/dark switch: picks the site's accent among the crewmate colours. */
export default function CrewColorPicker() {
  const [open, setOpen] = useState(false);
  const [current, setCurrent] = useState('Red');
  const [pet, setPet] = useState({unlocked: [], chosen: null});
  const [hat, setHat] = useState({unlocked: [], chosen: null});
  const wrap = useRef(null);

  useEffect(() => {
    setCurrent(savedCrewColor());
    const refresh = () => {
      setPet({unlocked: unlockedPets(), chosen: chosenPet()});
      setHat({unlocked: unlockedHats(), chosen: chosenHat()});
    };
    refresh();
    window.addEventListener('aurl-egg', refresh);
    return () => window.removeEventListener('aurl-egg', refresh);
  }, []);
  const colors = CREW_COLORS;
  useEffect(() => {
    if (!open) return undefined;
    const onDown = (e) => wrap.current && !wrap.current.contains(e.target) && setOpen(false);
    const onKey = (e) => e.key === 'Escape' && setOpen(false);
    document.addEventListener('mousedown', onDown);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDown);
      document.removeEventListener('keydown', onKey);
    };
  }, [open]);

  const choose = (name) => {
    saveCrewColor(name);
    applyCrewColor(name);
    setCurrent(name);
    setOpen(false);
  };
  const color = colors.find((c) => c.name === current) || CREW_COLORS[0];

  return (
    <div className={styles.wrap} ref={wrap}>
      <button
        type="button"
        className={styles.trigger}
        aria-haspopup="true"
        aria-expanded={open}
        aria-label={`Accent colour: ${color.name}. Change it`}
        title={`Accent colour: ${color.name}`}
        onClick={() => setOpen(!open)}>
        <span className={styles.swatch} style={{background: color.body, borderColor: color.shadow}} />
      </button>
      {open && (
        <div className={styles.menu} role="menu" aria-label="Crewmate colours">
          {colors.map((c) => (
            <button
              key={c.name}
              type="button"
              role="menuitemradio"
              aria-checked={c.name === current}
              className={`${styles.option} ${c.name === current ? styles.selected : ''}`}
              onClick={() => choose(c.name)}>
              <span className={styles.swatch} style={{background: c.body, borderColor: c.shadow}} />
              <span>{c.name}</span>
            </button>
          ))}
          {hat.unlocked.length > 0 && (
            <Extras
              label="Hat"
              items={hat.unlocked}
              chosen={hat.chosen}
              onChoose={chooseHat}
              viewBox="14 -14 36 30"
              render={(h) => CREW_SVG + h.svg}
            />
          )}
          {pet.unlocked.length > 0 && (
            <Extras label="Pet" items={pet.unlocked} chosen={pet.chosen} onChoose={choosePet} viewBox={PET_VIEWBOX} render={(p) => p.svg} />
          )}
        </div>
      )}
    </div>
  );
}

/** A row of icon buttons to pick one of the unlocked hats or pets, or none. */
function Extras({label, items, chosen, onChoose, viewBox, render}) {
  return (
    <div className={styles.extras} role="group" aria-label={label}>
      <span className={styles.extrasLabel}>{label}</span>
      <div className={styles.extrasRow}>
        <button type="button" className={`${styles.extra} ${chosen ? '' : styles.selected}`} aria-pressed={!chosen} title="None" onClick={() => onChoose('none')}>
          <span className={styles.none}>∅</span>
        </button>
        {items.map((it) => (
          <button
            key={it.name}
            type="button"
            className={`${styles.extra} ${chosen && chosen.name === it.name ? styles.selected : ''}`}
            aria-pressed={!!chosen && chosen.name === it.name}
            title={it.name}
            onClick={() => onChoose(it.name)}>
            <svg viewBox={viewBox} fill="none" aria-hidden="true" dangerouslySetInnerHTML={{__html: render(it)}} />
          </button>
        ))}
      </div>
    </div>
  );
}
