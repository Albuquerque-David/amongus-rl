// The landing page. Everything it states comes from the docs; the details live there.
import React, {useEffect, useRef} from 'react';
import Layout from '@theme/Layout';
import Link from '@docusaurus/Link';
import CodeBlock from '@theme/CodeBlock';
import ThemedImage from '@theme/ThemedImage';
import useBaseUrl from '@docusaurus/useBaseUrl';
import LogoMark from '@site/src/components/Logo';
import styles from './index.module.css';

const NOTICE =
  'This mod is not affiliated with Among Us or Innersloth LLC, and the content contained therein is not endorsed or otherwise sponsored by Innersloth LLC. ' +
  'Portions of the materials contained herein are property of Innersloth LLC. © Innersloth LLC.';

const SHELL = `uv sync
uv run pytest                              # the test suite, on the fake mod
uv run python scripts/random_match.py      # a random match on the fake mod (a toy game, not Among Us)`;

const PYTHON = `from amongus_rl import amongus_v1

env = amongus_v1.parallel_env(num_players=5, num_impostors=1)        # without mod_address it uses the fake mod
obs, infos = env.reset(seed=0)
while env.agents:
    actions = {a: env.action_space(a).sample(mask=obs[a]["action_mask"]) for a in env.agents}   # valid actions only
    obs, rewards, terminations, truncations, infos = env.step(actions)`;

const FEATURES = [
  {
    title: 'The real game, not a clone',
    text: 'The simulator is your own copy of Among Us, untouched. Rules, physics, roles and tasks are the game’s; the mod applies actions through the game’s own code paths.',
    to: '/project/architecture',
    link: 'Architecture',
  },
  {
    title: 'Standard APIs, every action',
    text: 'A PettingZoo ParallelEnv with state() and a Gymnasium wrapper. Movement, HUD buttons, the mouse and chat for every role and state, with a mask of what is valid at each step.',
    to: '/environment/actions',
    link: 'Actions',
  },
  {
    title: 'Only what a human could know',
    text: 'The player’s own state, the map around them with the game’s field of view, meetings, sabotages, the task list and, optionally, the screen pixels.',
    to: '/environment/observation',
    link: 'Observation',
  },
  {
    title: 'Develop without the game',
    text: 'A fake mod speaks the same protocol. The tests and the CI run on it, and parallel_env() starts one when you give no address.',
    to: '/getting-started/installation',
    link: 'Installation',
  },
  {
    title: 'Bots and several copies',
    text: 'Scripted bots that play both roles, at three levels, fill the other seats. Run the game in a window, off-screen or with no graphics, and several copies at once on Linux.',
    to: '/running/multiple-copies',
    link: 'Several copies',
  },
  {
    title: 'Checks itself',
    text: 'A debug mode cross-checks every observation, state and reward before you train.',
    to: '/environment/debug-mode',
    link: 'Debug mode',
  },
];

const PIPELINE = [
  {name: 'Your code', detail: 'reset() and step()'},
  {name: 'amongus_rl', detail: 'Python: observations, masks, rewards'},
  {name: 'Local socket', detail: 'TCP, JSON Lines'},
  {name: 'The mod', detail: 'BepInEx, C#: reads and presses'},
  {name: 'Among Us', detail: 'the real game, its own rules'},
];

function Hero() {
  const video = useRef(null);
  useEffect(() => {
    // People who ask for reduced motion get the poster and the controls instead of a looping video.
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches && video.current) {
      video.current.pause();
      video.current.controls = true;
    }
  }, []);
  return (
    <header className={styles.hero}>
      <div className={styles.heroText}>
        <LogoMark height={84} className={styles.heroMark} />
        <h1 className={styles.title}>Train agents in the real Among Us</h1>
        <p className={styles.lead}>
          amongus-rl is a reinforcement-learning environment where the simulator is the game itself: single-agent RL, with multi-agent RL as an experimental feature. Your
          agent plays through the standard PettingZoo and Gymnasium APIs, acts like a human with keyboard and mouse, and only observes what a human
          player could see or know.
        </p>
        <div className={styles.actions}>
          <Link className={styles.primary} to="/getting-started/installation">
            Get started
          </Link>
          <Link className={styles.secondary} to="/overview">
            Read the docs
          </Link>
        </div>
      </div>
      <figure className={styles.heroMedia}>
        <div className={styles.frame}>
          <video
            ref={video}
            className={styles.video}
            src={useBaseUrl('/media/trained-agent.mp4')}
            poster={useBaseUrl('/media/trained-agent.webp')}
            autoPlay
            muted
            loop
            playsInline
            preload="auto"
            aria-label="A trained agent, Bot0 in red, doing its tasks in the real game"
          />
        </div>
        <figcaption className={styles.caption}>
          A PPO policy trained with no GPS hint or curriculum, playing the real game at twice its speed. It is Bot0, in red.
          One 600-step episode.
        </figcaption>
      </figure>
    </header>
  );
}

function Compare() {
  return (
    <section className={styles.section}>
      <div className={styles.sectionHead}>
        <h2>Trained and random, side by side</h2>
      </div>
      <div className={styles.pair}>
        <figure>
          <video
            src={useBaseUrl('/media/trained-agent.mp4')}
            poster={useBaseUrl('/media/trained-agent.webp')}
            muted
            playsInline
            controls
            preload="none"
          />
          <figcaption>
            <strong>Trained policy.</strong> It walks from the Cafeteria to Admin (Swipe Card), Electrical and Navigation (Divert Power, both halves) and
            Weapons: 3 of its 4 tasks.
          </figcaption>
        </figure>
        <figure>
          <video
            src={useBaseUrl('/media/random-agent.mp4')}
            poster={useBaseUrl('/media/random-agent.webp')}
            muted
            playsInline
            controls
            preload="none"
          />
          <figcaption>
            <strong>Random policy.</strong> It stays in the Cafeteria and opens the map. No task done.
          </figcaption>
        </figure>
      </div>
      <p className={styles.note}>
        Each clip is one 600-step episode (100 s of game time) shown at twice the game’s speed. The crewmate has 4 tasks. How the policy was
        trained: <Link to="/training/ppo-example">PPO example</Link>.
      </p>
    </section>
  );
}

function Pipeline() {
  return (
    <section className={styles.section}>
      <h2>How a step travels</h2>
      <ol className={styles.pipeline}>
        <span className={styles.packet} aria-hidden="true" />
        {PIPELINE.map((p) => (
          <li key={p.name}>
            <span className={styles.node}>{p.name}</span>
            <span className={styles.nodeDetail}>{p.detail}</span>
          </li>
        ))}
      </ol>
      <p className={styles.note}>
        The mod applies the actions, lets the game run a fixed amount of game time and returns the state; by default the game then waits, frozen,
        for your next step. <Link to="/project/architecture">Architecture</Link> and <Link to="/running/time">Time</Link> explain the details.
      </p>
    </section>
  );
}

function Features() {
  return (
    <section className={styles.section}>
      <h2>What you get</h2>
      <div className={styles.features}>
        {FEATURES.map((f) => (
          <div key={f.title} className={styles.feature}>
            <h3>{f.title}</h3>
            <p>{f.text}</p>
            <Link to={f.to}>{f.link}</Link>
          </div>
        ))}
      </div>
    </section>
  );
}

function QuickStart() {
  return (
    <section className={styles.section}>
      <h2>Try it in five minutes, without the game</h2>
      <div className={styles.code}>
        <CodeBlock language="bash" title="Shell">
          {SHELL}
        </CodeBlock>
        <CodeBlock language="python" title="Python">
          {PYTHON}
        </CodeBlock>
      </div>
      <p className={styles.note}>
        To play the real game (Linux, Steam + Proton, your own copy of Among Us, BepInEx 6 and the .NET SDK 8), follow{' '}
        <Link to="/getting-started/real-game">Game setup</Link>.
      </p>
    </section>
  );
}

function SeesMap() {
  return (
    <section className={styles.section}>
      <div className={styles.results}>
        <div>
          <h2>What your agent sees</h2>
          <p>
            The map around the player, measured from your own copy of the game: walkable floor, walls, consoles, vents and doors, cut by the game’s own
            field of view. With it come the player’s state, the task list, meetings, sabotages and, if you want, the screen pixels. Nothing a human
            player could not see or know.
          </p>
          <Link to="/environment/observation">The observation</Link>
        </div>
        <ThemedImage
          className={styles.chart}
          alt="The Skeld as the extraction script measures it: the walkable floor, the task consoles, a planned path from the Cafeteria to Admin, and the 16 x 16-unit map window around the player, drawn on the right as 32 x 32 cells."
          sources={{light: useBaseUrl('/img/skeld-map-light.png'), dark: useBaseUrl('/img/skeld-map-dark.png')}}
        />
      </div>
    </section>
  );
}

function Notice() {
  return (
    <section className={styles.noticeWrap}>
      <div className={styles.notice}>
        <p>
          <em>{NOTICE}</em>
        </p>
        <p>
          A non-commercial research project. The mod shows an on-screen stamp and only operates in Local/Practice mode or on a local/private server.
          It does not distribute the game: everyone uses their own copy. Never use it against the official servers. See{' '}
          <Link to="/project/responsible-use">Responsible use</Link>.
        </p>
      </div>
    </section>
  );
}

/** Sections fade in as they scroll into view. The hidden starting state is only applied once this runs, so without JS everything shows. */
function useReveal() {
  useEffect(() => {
    const main = document.querySelector('main');
    if (!main || !('IntersectionObserver' in window) || window.matchMedia('(prefers-reduced-motion: reduce)').matches) return undefined;
    const sections = Array.from(main.querySelectorAll('section'));
    sections.forEach((el) => el.classList.add(styles.reveal));
    const io = new IntersectionObserver(
      (entries) =>
        entries.forEach((e) => {
          if (e.isIntersecting) {
            e.target.classList.add(styles.revealed);
            io.unobserve(e.target);
          }
        }),
      {rootMargin: '0px 0px -8% 0px'},
    );
    sections.forEach((el) => io.observe(el));
    return () => io.disconnect();
  }, []);
}

export default function Home() {
  useReveal();
  return (
    <Layout
      title="A reinforcement-learning environment on the real Among Us"
      description="A Gymnasium and PettingZoo environment where the simulator is the real Among Us game, driven by a small mod.">
      <main className={styles.main}>
        <Hero />
        <Compare />
        <Pipeline />
        <Features />
        <QuickStart />
        <SeesMap />
        <Notice />
      </main>
    </Layout>
  );
}
