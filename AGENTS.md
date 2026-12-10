# Renderer changes

The showcase and downstream applications exercise different engine paths. Before marking a renderer change ready, compare the studio, world-flight and streaming suites with the last validated demo revision. Run the scene-feedback check on the candidate.

For `game-features`, also run the downstream integration benchmark against its current dependency pin on the same GPU. The integration checkout on a shared workstation can be found with `git config --get vgm.integrationCheckout`. Its project instructions describe the joint check. Keep private application names, screenshots and measurements in that checkout.

Record which engine commit both suites tested on the PR. Repeat the comparison when the renderer or its build inputs change. Investigate regressions in either workload before moving the dependency pin.
