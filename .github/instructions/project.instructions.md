---
description: Developement guidelines for the project
# applyTo: 'Describe when these instructions should be loaded by the agent based on task context' # when provided, instructions will automatically be added to the request context when the pattern matches an attached file
---

<!-- Tip: Use /create-instructions in chat to generate content with agent assistance -->

* Support application options through both the command line and YAML, maintaining consistent behavior and precedence.
* Use lower_snake_case for C++ class names and enum identifiers in this repository.
* Name private C++ data members with a leading underscore and no trailing underscore.
* Prefer including the header that defines a type; use forward declarations only to avoid circular dependencies.
* Keep `key_frame_database`'s inverted file keyed by actual word IDs. FBOW word IDs may exceed the reported vocabulary size, so do not replace the sparse map with an index-by-vocabulary-size container.
