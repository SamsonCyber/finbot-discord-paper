Feature: Chart fetch race and fallback
  As Finbot Discord agent
  I need TV+matplotlib chart fetch to ship real images or structured errors

  Background:
    Given chart hooks are isolated to a temp directory
    And remote TV chart service is configured for tests

  Scenario: Happy path TV ships image-ready PNG
    Given TV capture returns valid PNG bytes
    And matplotlib capture is available
    When I fetch a chart for ticker "AAPL" timeframe "D"
    Then the result is image_ready
    And the image file exists with PNG or JPEG magic
    And source is "tv" or "matplotlib"

  Scenario: TV fails then matplotlib backup ships
    Given TV capture fails with error "host down"
    And matplotlib capture returns valid PNG bytes
    When I fetch a chart for ticker "MSFT" timeframe "D"
    Then the result is image_ready
    And source is "matplotlib"
    And the image file exists with PNG or JPEG magic
    And is_backup is true

  Scenario: Both backends fail with structured error
    Given TV capture fails with error "tv dead"
    And matplotlib capture fails with error "mpl dead"
    When I fetch a chart for ticker "ZZZ" timeframe "D"
    Then the result is not image_ready
    And source is "none"
    And error is present
    And image_path is empty

  Scenario: Invalid empty ticker
    When I fetch a chart for empty ticker timeframe "D"
    Then the result is not image_ready
    And source is "none"
    And error is present
