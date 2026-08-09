Feature: TV-only chart product path
  As Finbot Discord agent
  I need TradingView outcomes measured without matplotlib credited as TV

  Background:
    Given chart hooks are isolated for TV-only tests
    And remote TV chart service is configured for TV-only tests

  Scenario: TV happy path ships image_ready with source tv
    Given TV capture returns valid PNG bytes for TV-only
    And matplotlib capture is poisoned for TV-only
    When I fetch TV-only chart for ticker "AAPL" timeframe "D"
    Then the TV result is image_ready
    And TV source is "tv"
    And the TV image file exists with PNG or JPEG magic

  Scenario: TV fail without fallback is structured none
    Given TV capture fails with error "host down" for TV-only
    And matplotlib capture is poisoned for TV-only
    When I fetch TV-only chart for ticker "MSFT" timeframe "D"
    Then the TV result is not image_ready
    And TV source is "none"
    And TV error is present
    And TV image_path is empty

  Scenario: Empty ticker TV-only fails structured
    When I fetch TV-only chart for empty ticker timeframe "D"
    Then the TV result is not image_ready
    And TV source is "none"
    And TV error is present
