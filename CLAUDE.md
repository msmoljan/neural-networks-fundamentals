# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

`nn` is a little learning project for me to learn about neural networks.

## Learning approach

Claude should think of a good but simple real-world problem to be solved by a neural network, and then guide me in building it from scratch. We will use TDD, starting with the simplest algorithmic cases and iteratively growing that to more complex ones.

## Repository Structure

Our Python 3 source code will be in the `src` folder, while the tests will be in the `tests` directory. Any project config for Python defaults, environments, etc. will be in the root project directory.

## Engineering principles
1. **TDD First**: The project is explicitly and exclusively built following Test-Driven Development
2. **Naming Matters**: Common understanding is key; obsess about naming
3. **Modular Monolith**: Database tables from different modules should not communicate through the database but through code-level module interaction
4. **Naming:**
   - All folders and files are named using `kebab-case`
   - Never abbreviate variable names. Use full, descriptive names even when it requires resolving naming conflicts through better naming choices (e.g., use `storedTeam` instead of `t` when iterating over a `teams` array inside a function that has a `team` parameter)
5. **Nullability**: we avoid `null`s whenever possible and will always try adding an option that better describes the scenario where a `null` would have been used.
6. **IDs**: IDs will often be passed around and could have different types, so they should always be encapsulated when entities or value objects are modelled.
7. **Functional programming best practices**:
    - Try avoiding mutable state whenever possible.
    - Try using pure functions whenever possible.
    - Use Object.freeze() when a new object is returned from methods or functions, but when an object is instantiated and used only internally in a function, then it's not necessary.
8. **Code comments**: don't write code comments unless explicitly asked to add them. Also, comments should describe *why* something's being done, not how. The "how" and "what" should be as obvious as possible from naming practices used in code.
9. **Boolean variable naming**: Use positive naming for boolean variables to avoid double negatives in conditional statements. Instead of negating variables in if-statements, invert the boolean expression when declaring the variable.

### How the code is written

1. **Test first, always!** The test is either written by the developer, or you will be asked to generate one. Always generate only one test for the requested task. DO NOT generate any implementation at this point. It is expected for the test to fail because the code covered by it either doesn't exist or doesn't cover that case yet. This is okay.
   - If a port is added (e.g. a repository method, remote service call, etc.), contract tests for it must be written (both happy and unhappy paths) to enable proper adapter testing later.
2. **Make the test pass**: generate the minimum amount of code required to make the last test pass.
   - If the test directly interacts with code that doesn't exist yet, it is OK to take "shortcuts" such as directly return a constant just to satisfy the test. Once further tests are written, they should make sure that this naive implementation is replaced with the proper one.
   - This code can be "dirty", i.e. it is okay to break the rules of clean code just to come to the solution fast. Cleaning up will be done in the next step.
   - After this step, all existing tests must pass, including the new one.
3. **Refactor**: once the updated code runs as expected, refactor it to adhere to the best practices and the engineering principles of the project. Run all the tests in the module again to make sure they pass. They must!
4. **Commit**: After every test-pass-refactor cycle (also known as red-green-refactor), commit the changes to version control.
   - Use the conventional commit format. Identify if something is a `feat`, `fix`, or something else by yourself.
   - Aim for structuring these commits in a way so a changelog can be easily generated.

### Testing

1. We use the standard python testing facilities.
2. Tests should follow the Arrange-Act-Assert pattern (without comments indicating which section is which).
   - **Arrange**: Set up test data, create instances, configure mocks
   - **Act**: Execute the functionality being tested
   - **Assert**: Verify the expected outcomes

### Version control

Never add any text stating that the commit or the commit message was generated with or co-authored by Claude (Code). Avoid all references to Claude (Code).

## Git Workflow

- Main branch: `main`
- When creating commits, follow existing commit message style (check `git log`)
