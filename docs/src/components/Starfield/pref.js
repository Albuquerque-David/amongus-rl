// The reader's choice to show the animated background or not (the navbar's star button); on by default.
const KEY = 'amongus-rl-stars';

export function starsOn() {
  try {
    return window.localStorage.getItem(KEY) !== 'off';
  } catch {
    return true;
  }
}

export function setStarsOn(on) {
  try {
    window.localStorage.setItem(KEY, on ? 'on' : 'off');
  } catch {
    // storage disabled: the choice lasts for this page only
  }
  window.dispatchEvent(new Event('aurl-stars'));
}
