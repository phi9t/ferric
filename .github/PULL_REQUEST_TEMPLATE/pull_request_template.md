## Description
<!-- Provide a brief description of the changes in this PR -->

## Type of Change
<!-- Mark the relevant option with an "x" -->
- [ ] Bug fix (non-breaking change which fixes an issue)
- [ ] New feature (non-breaking change which adds functionality)
- [ ] Breaking change (fix or feature that would cause existing functionality to not work as expected)
- [ ] Documentation update
- [ ] Code refactoring
- [ ] Performance improvement
- [ ] Test addition/improvement

## Related Issues
<!-- Link to related issues, e.g., "Fixes #123" or "Closes #456" -->
- Fixes #(issue number)

## Changes Made
<!-- List the specific changes made in this PR -->
- Change 1
- Change 2
- Change 3

## Language(s) Affected
<!-- Mark all that apply -->
- [ ] C++
- [ ] Rust
- [ ] Python
- [ ] Build system (Bazel)
- [ ] Documentation only

## Testing
<!-- Describe the tests you ran to verify your changes -->

### Test Coverage
- [ ] Unit tests added/updated for C++ code
- [ ] Unit tests added/updated for Rust code
- [ ] All tests passing locally
- [ ] Manual testing performed

### Test Commands Run
```bash
# Commands used to test changes
bazel test //path/to/tests
```

### Test Output
```
# Paste relevant test output here (if applicable)
```

## Code Quality
<!-- Verify all items before submitting -->

### Formatting
- [ ] C++ code formatted with `clang-format`
- [ ] Rust code formatted with `rustfmt`
- [ ] Code follows project style guidelines

### Linting
- [ ] No new `clang-tidy` warnings
- [ ] No new `clippy` warnings
- [ ] All linter checks passing

### Documentation
- [ ] Code comments added/updated
- [ ] Public APIs documented
- [ ] README updated (if needed)
- [ ] CHANGELOG updated (if applicable)

## Review Checklist
<!-- For reviewers and author to verify -->

- [ ] Code follows ENGINEERING.md guidelines
- [ ] No use of `using namespace` in C++ code
- [ ] Proper use of logging (explicit native status codes, tracing for Rust)
- [ ] All functions have unit tests
- [ ] Edge cases tested
- [ ] Error handling implemented
- [ ] `scripts/desensitize.sh` and PR commit scrub pass; no sensitive
      information in code, commit text, or PR text
- [ ] Backward compatibility maintained (or breaking changes documented)

## Screenshots/Output
<!-- If applicable, add screenshots or command output -->

```
# Paste relevant output here
```

## Performance Impact
<!-- Does this change affect performance? -->
- [ ] No performance impact
- [ ] Performance improved
- [ ] Performance may be affected (explain below)

**Performance notes:**
<!-- Explain any performance implications -->

## Breaking Changes
<!-- List any breaking changes and migration steps -->
- [ ] No breaking changes
- [ ] Breaking changes documented below

**Breaking changes:**
<!-- Describe breaking changes and how to migrate -->

## Additional Notes
<!-- Any additional information that reviewers should know -->

## Checklist Before Requesting Review
- [ ] Self-review completed
- [ ] Code builds successfully
- [ ] All tests pass
- [ ] Documentation is complete
- [ ] Ready for review

---

<!-- 
Thank you for contributing to Ferric Continuum! 
Please ensure you've read CONTRIBUTING.md before submitting.
-->

