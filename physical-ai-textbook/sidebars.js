/** @type {import('@docusaurus/plugin-content-docs').SidebarsConfig} */
const sidebars = {
  tutorialSidebar: [
    {
      type: 'category',
      label: 'Getting Started',
      items: ['intro'],
    },
    {
      type: 'category',
      label: 'Module 1: Robotic Nervous System (ROS 2)',
      items: [
        'module1/intro',
        'module1/ros2-architecture',
        'module1/nodes-topics-services',
        'module1/packages-and-build',
        'module1/qos-settings',
        'module1/launch-files'
      ],
    },
    {
      type: 'category',
      label: 'Module 2: Digital Twin (Gazebo & Unity)',
      items: [
        'module2/intro',
        'module2/gazebo-simulation',
        'module2/unity-robotics',
        'module2/sim-to-real-transfer',
        'module2/sdf-modeling',
        'module2/unity-setup'
      ],
    },
    {
      type: 'category',
      label: 'Module 3: AI-Robot Brain (NVIDIA Isaac)',
      items: [
        'module3/intro',
        'module3/isaac-platform',
        'module3/isaac-sim',
        'module3/isaac-ros',
        'module3/isaac-gym',
        'module3/perception-and-planning'
      ],
    },
    {
      type: 'category',
      label: 'Module 4: Vision-Language-Action (VLA)',
      items: [
        'module4/intro',
        'module4/vla-concepts',
        'module4/vision-language-models',
        'module4/action-planning',
        'module4/vla-implementation',
        'module4/applications'
      ],
    },
    {
      type: 'category',
      label: 'Module 5: Humanoid Robot Development & Kinematics',
      items: [
        'module5/intro',
        'module5/humanoid-design',
        'module5/kinematics',
        'module5/walking-algorithms',
        'module5/balance-control',
        'module5/humanoid-simulation'
      ],
    },
    {
      type: 'category',
      label: 'Module 6: Conversational Robotics with GPT integration',
      items: [
        'module6/intro',
        'module6/conversational-robotics',
        'module6/gpt-integration',
        'module6/dialogue-systems',
        'module6/voice-input-output',
        'module6/implementation'
      ],
    },
    {
      type: 'category',
      label: 'Appendices',
      items: [
        'appendices/mnemonics',
        'appendices/platform-comparison',
        'appendices/exercises',
        'appendices/glossary'
      ],
    }
  ],
};

export default sidebars;