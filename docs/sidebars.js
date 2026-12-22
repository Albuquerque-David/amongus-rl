/** @type {import('@docusaurus/plugin-content-docs').SidebarsConfig} */
const sidebars = {
  docs: [
    {type: 'doc', id: 'intro', label: 'Overview'},
    {
      type: 'category',
      label: 'Getting started',
      collapsed: false,
      items: ['getting-started/installation', 'getting-started/real-game'],
    },
    {
      type: 'category',
      label: 'Running the game',
      items: ['running/execution-modes', 'running/multiple-copies', 'running/time', 'running/troubleshooting'],
    },
    {
      type: 'category',
      label: 'Environment',
      items: [
        'environment/overview',
        'environment/observation',
        'environment/actions',
        'environment/mouse',
        'environment/llm-chat',
        'environment/rewards-and-episodes',
        'environment/assistance',
        'environment/map-and-navigation',
        'environment/rules-and-lab-shortcuts',
        'environment/debug-mode',
      ],
    },
    {
      type: 'category',
      label: 'Training',
      items: [
        'training/training-flow',
        'training/examples',
        {type: 'doc', id: 'training/ppo-example', label: 'PPO with Stable-Baselines3'},
        'training/cleanrl-ppo',
        'training/cleanrl-dqn',
        'training/sb3-algorithms',
        'training/ippo-marl',
      ],
    },
    {
      type: 'category',
      label: 'Bots and metrics',
      items: ['bots/bots', 'bots/metrics-and-recording'],
    },
    {
      type: 'category',
      label: 'Reference',
      items: [
        {type: 'doc', id: 'reference/spaces', label: 'Exact indices (generated)'},
        'reference/tasks',
        {
          type: 'category',
          label: 'Maps',
          items: ['reference/maps/skeld', 'reference/maps/mira-hq', 'reference/maps/polus', 'reference/maps/airship', 'reference/maps/fungle'],
        },
        'reference/protocol',
        'reference/mod-config',
      ],
    },
    {
      type: 'category',
      label: 'Project',
      items: [
        'project/architecture',
        'project/security',
        'project/responsible-use',
        'project/third-party',
        'project/contributing',
        'project/roadmap',
      ],
    },
  ],
};

export default sidebars;
