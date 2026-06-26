# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [3.0.0] - 2024-06-26

### Added

- Advanced No-HR model with comprehensive game-context features
- Calibration reporting and model performance tracking
- Rollback tooling for model version management
- Database migration system with versioning
- API authentication and JWT-based access control
- Health and admin endpoints with model metadata
- Weather integration with fallback support
- Docker and Docker Compose support
- Comprehensive test suite with model validation
- Isotonic calibration for improved probability estimates

### Changed

- Reorganized project structure for better developer navigation
- Modular frontend architecture with primary dashboard and legacy UI
- Improved error handling and logging throughout
- Enhanced database schema with extended feature columns

### Fixed

- Statcast pitcher matching from 0% to 97.7%
- Model training/serving consistency issues
- Team strength calculation for live predictions
- Feature default handling for missing data

## [2.5.0] - 2024-05-30

### Added

- No-HR model implementation
- Expanded feature set for game context
- Feature backfilling utilities

### Fixed

- Database schema consistency
- Migration ordering issues

## [2.0.0] - 2024-05-01

### Added

- Initial FastAPI backend
- SQLite database with full schema
- Frontend dashboard implementation
- Player data ingestion pipeline

## [1.0.0] - 2024-04-01

### Added

- Core ML model implementation
- Initial prediction engine
- Dashboard prototype
