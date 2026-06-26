# Contributing to Diamond Savant

Thank you for your interest in contributing! This document provides guidelines for contributing to the project.

## Getting Started

1. Fork the repository
2. Clone your fork: `git clone https://github.com/yourusername/diamond-savant.git`
3. Create a feature branch: `git checkout -b feature/your-feature-name`
4. Set up your development environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements_ds.txt
   ```

## Development Workflow

1. Make your changes in a feature branch
2. Write tests for new functionality: `python3 -m pytest tests/`
3. Ensure all tests pass: `python3 -m pytest tests/`
4. Follow PEP 8 style guidelines
5. Commit with clear, descriptive messages
6. Push to your fork and open a Pull Request

## Code Style

- Python code should follow [PEP 8](https://www.python.org/dev/peps/pep-0008/)
- Use type hints where possible
- Write docstrings for public functions and classes
- Keep line length to 100 characters where practical

## Testing

- All new features should include tests
- Run the test suite: `python3 -m pytest tests/`
- Current test coverage includes:
  - feature defaults and edge cases
  - model artifact resolution
  - database migrations
  - API authentication and endpoints
  - dashboard payload structure

## Reporting Bugs

Please open an issue with:

- A clear, descriptive title
- Description of the expected behavior
- Description of the actual behavior
- Steps to reproduce
- Python version and OS information

## Feature Requests

Feature requests are welcome! Please open an issue with:

- A clear description of the feature
- Use cases or motivation for the feature
- Possible implementation approach (if you have one)

## Pull Request Guidelines

- Keep PRs focused on a single feature or bug fix
- Update documentation if your changes affect user-facing behavior
- Add tests for new functionality
- Update the relevant sections of README.md if needed
- Reference any related issues

## Questions?

Open an issue and we'll be happy to help!

---

**Note on Model Training:** Training large ML models requires significant computational resources. If you're working on model improvements, consider:

- Testing on smaller datasets first
- Using `--dry-run` flags where available
- Creating feature branches for experimentation

## License

By contributing to Diamond Savant, you agree that your contributions will be licensed under the MIT License.
