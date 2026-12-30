# Project skills

[Codex discovery and file format](https://developers.openai.com/codex/skills/) use SKILL.md with YAML name and description under .agents/skills from the working directory up to the repository root. Open the relevant file explicitly or try $toy-sorty-hardware in a fresh session. File validation and manual reading do not establish live discovery.

| Skill suffix after toy-sorty- | Use |
|---|---|
| hardware | Pin evidence, libraries, commissioning |
| calibration | Depth and independent transform verification |
| navigation | Reacquisition, obstacles, zone interiors |
| manipulation | Joint loads, holds, sag |
| architecture | State boundaries, time and serial |
| testing | Scenarios, replay, trials |

Each entry links to its detailed guide. Run the repository tests after changing frontmatter or links. See [source review](SKILLS_SOURCES.md).
