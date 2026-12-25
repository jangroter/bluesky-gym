# TODO: changes needed in BlueSkyHRL

Do this once training here is finished and no other work is running in BlueSkyHRL.

- [ ] Copy `policies/sector_cr/loader.py` and the policy folders to `plugins/CRTools/policies/`.
- [ ] In `plugins/CR.py`, load the model with `load_policy("plugins/CRTools/policies/<name>", center=schiphol)`,
      with `ma_base_v1` as default. Pass `center=schiphol`: the default in `config.json` is the training
      location, and the current plugin projects around Schiphol.
- [ ] Replace `_get_obs` and the action scaling by `dh, dv = policy.act(traffic)`. `traffic` holds arrays with one
      value per aircraft: `lat`, `lon`, `hdg`, `target_hdg` (`traf.target_heading`), `cas`, `gs`, `alt`, `cas_min`,
      `cas_max` (`fn.get_speed_limits_at_altitude`). Units are degrees, m/s and m.
      `dh` is in degrees and `dv` in m/s CAS. Keep the speed limits and the `merge_rwy` check as they are.
- [ ] Add a `CRPOLICY <name>` stack command, so a scenario can choose the model.
- [ ] Check that `ma_base_v1` gives the same aircraft tracks before and after the change.
- [ ] Confirm that `asas_pzr = 3.0` (NM) in `settings.cfg` is the intended separation. Training uses 5.5 NM.
- [ ] Set `SUMMARYLOGFOLDER` and `FLIGHTLOGFOLDER` for every run. Both default to `output/jan_2024_SA`, the July
      scenario doesn't override this, and `FlightLogger` appends to existing files.
