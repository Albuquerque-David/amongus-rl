// The easter egg's little game, kept in the browser (localStorage): one crew colour is secretly the impostor. Each ejection ejects the reader's colour;
// to find the impostor they change colour (the picker) and eject again. Each impostor found unlocks a hat for the logo's crewmate and a pet that
// follows the cursor, and a new impostor is drawn.
import {CREW_COLORS} from '../CrewColorPicker/colors';
import {HATS, PETS} from './mark';

const KEY = 'amongus-rl-egg';

export function eggState() {
  try {
    return JSON.parse(window.localStorage.getItem(KEY)) || {};
  } catch {
    return {};
  }
}

function save(state) {
  try {
    window.localStorage.setItem(KEY, JSON.stringify(state));
  } catch {
    // storage disabled: the round lasts for this page only
  }
  window.dispatchEvent(new Event('aurl-egg'));
}

function drawImpostor() {
  return CREW_COLORS[Math.floor(Math.random() * CREW_COLORS.length)].name;
}

/** The current round's impostor colour, drawn the first time it is needed (the logo's clue needs it before any ejection). */
export function currentImpostor() {
  const s = eggState();
  if (!s.impostor) {
    s.impostor = drawImpostor();
    s.tries = 0;
    save(s);
  }
  return s.impostor;
}

/** Ejects the crewmate of colour `name`; returns {name, impostor: bool, tries, wins, firstWin}. */
export function eject(name) {
  const s = eggState();
  if (!s.impostor) {
    s.impostor = drawImpostor();
    s.tries = 0;
  }
  s.tries = (s.tries || 0) + 1;
  const impostor = name === s.impostor;
  const result = {name, impostor, tries: s.tries, wins: s.wins || 0, firstWin: false};
  if (impostor) {
    s.wins = (s.wins || 0) + 1;
    result.wins = s.wins;
    result.firstWin = s.wins === 1;
    s.impostor = drawImpostor(); // a new impostor for the next round
    s.tries = 0;
  }
  save(s);
  return result;
}


/** The hats unlocked so far (one per impostor found, in HATS order); the newest is the one worn. */
export function unlockedHats() {
  return HATS.slice(0, Math.min(eggState().wins || 0, HATS.length));
}

/** The pets unlocked so far (one per impostor found, in PETS order). */
export function unlockedPets() {
  return PETS.slice(0, Math.min(eggState().wins || 0, PETS.length));
}

const PET_KEY = 'amongus-rl-pet';
/** The pet the reader chose ('none' to hide it); by default the newest unlocked one. */
export function chosenPet() {
  const pets = unlockedPets();
  let name = null;
  try {
    name = window.localStorage.getItem(PET_KEY);
  } catch {
    // storage disabled
  }
  if (name === 'none') return null;
  return pets.find((p) => p.name === name) || pets[pets.length - 1] || null;
}
export function choosePet(name) {
  try {
    window.localStorage.setItem(PET_KEY, name);
  } catch {
    // storage disabled
  }
  window.dispatchEvent(new Event('aurl-egg'));
}

const HAT_KEY = 'amongus-rl-hat';
/** The hat the reader chose ('none' for no hat); by default the newest unlocked one. */
export function chosenHat() {
  const hats = unlockedHats();
  let name = null;
  try {
    name = window.localStorage.getItem(HAT_KEY);
  } catch {
    // storage disabled
  }
  if (name === 'none') return null;
  return hats.find((h) => h.name === name) || hats[hats.length - 1] || null;
}
export function chooseHat(name) {
  try {
    window.localStorage.setItem(HAT_KEY, name);
  } catch {
    // storage disabled
  }
  window.dispatchEvent(new Event('aurl-egg'));
}
