# SpongeX Recommendations

This document covers practical urban flood-resilience actions, the recommendation
engine currently used by SpongeX, and suggested next steps for improving the
project.

## Urban flood-resilience actions

Use the app's site assessment to identify concerns, then have local drainage,
terrain, and land-use data checked before selecting or sizing an intervention.
The actions below are planning options, not site-specific engineering designs.

| Site condition to investigate | Potential planning actions |
| --- | --- |
| Extensive roofs, roads, or other impervious cover | Assess opportunities for permeable paving, rainwater harvesting, green roofs, and on-site runoff detention. Confirm that soils, groundwater, contamination, and maintenance needs make infiltration appropriate. |
| Low vegetation or concentrated surface runoff | Consider rain gardens, vegetated swales, tree pits, and connected green corridors where grades, utilities, and available space permit. Provide safe overflow routes for storms that exceed design capacity. |
| Low-lying terrain or persistent ponding | Preserve natural flow paths and flood storage. Assess detention or retention areas and safe overland routes; avoid directing runoff toward neighboring properties. |
| Drainage blockage or limited nearby drainage | Inspect and maintain existing inlets and drains first. Survey downstream capacity and outfalls before proposing new connections or increasing conveyance. |
| Flood exposure affecting people or critical services | Pair physical measures with warnings, evacuation/access planning, protection of electrical equipment, and continuity plans for essential services. |
| Existing wetlands, water bodies, or green buffers | Protect these assets and their connections to the wider drainage system; avoid treating them as unused development space. |

Prioritize interventions using local flood records, community experience, asset
criticality, lifecycle cost, maintenance capacity, and the effects on downstream
areas. Consult local authorities and qualified civil or water-resources
professionals before construction.

## How the recommendation engine works

The dashboard passes the existing model probability and classification, the
selected rainfall scenario, available environmental observations, the Open-Meteo
weather response, nearby historical flood observations, and SHAP contributions
to `generate_recommendations` in
[recommendation_engine.py](./recommendation_engine.py). The engine combines
configurable safety thresholds with evidence-driven planning, drainage,
nature-based, and preventive recommendations. Each result carries its category,
priority, explanation, evidence, suggested action, source, location, and
assessment timestamp. It does not call a generative AI service.

Critical and elevated alerts use the existing model probability bands (65% and
35%). They describe model-estimated risk, not a verified flood or official
warning. User-selected rainfall is always labeled as a model scenario, not an
observation. Recommendations recalculate on Streamlit reruns; this application
does not continuously monitor a location. Weather responses are cached for up
to 15 minutes. Environmental sources may use local caches whose retrieval
timestamps are not recorded.

### Data sources and limitations

- Weather: existing Open-Meteo API call, now including hourly precipitation for
  the next-24-hour forecast when returned by the API.
- Terrain: local CartoDEM and Copernicus DEM service, with Open-Elevation as the
  existing fallback.
- Drainage: local HOTOSM/OpenStreetMap geometry or the live Overpass API.
- Historical floods: nearby positive events in
  `data/historical_flood_observations.csv`, limited to a 1 km search radius and
  attributed to the dataset's recorded source.
- Explainability: existing model's local SHAP explainer, only used for
  recommendation evidence when the corresponding feature input is available.
- Land cover: no verified live land-cover integration is configured. The
  previous coordinate-derived fallback and its legacy cache entries were not
  genuine ESA measurements; they are now excluded and presented as unavailable.
- Prediction inputs: the existing model still uses its prior fallback feature
  values to preserve its input contract. Recommendation evidence does not treat
  those fallback values as measured environmental data.

Thresholds in `SAFETY_THRESHOLDS` are screening triggers, not local statutory
design criteria. Recommendations and `assess_risk` outputs are not hydraulic
designs, engineering certification, emergency warnings, or construction
quantities. Verify conditions with local authorities and qualified
professionals.

## Suggested project improvements

1. **Validate recommendations against observed outcomes.** Compare model
   predictions and recommendation triggers with held-out flood events and
   locations. Report data coverage, evaluation period, and performance by city
   and event type.
2. **Make input provenance visible.** Show the source, timestamp, spatial
   resolution, and availability of terrain, land-cover, drainage, rainfall,
   and flood-observation inputs. Distinguish measured values from defaults or
   unavailable data.
3. **Harden recommendation inputs.** Check that probability and percentages are
   within valid ranges, values are finite, required metrics are present, and
   SHAP feature records have the expected structure. Surface invalid or missing
   data instead of producing misleading targets.
4. **Document and review engineering assumptions.** For every computed target,
   document equations, units, design-storm assumptions, runoff coefficients,
   applicable local standards, and limitations. Have the formulas reviewed by a
   qualified drainage engineer.
5. **Add focused automated tests.** Cover each trigger, boundary values,
   missing/invalid inputs, no SHAP factors, and consistency between the
   displayed recommendation and the underlying assessment. Keep tests
   deterministic and independent of live APIs.
6. **Communicate uncertainty and decision limits.** Present model probability
   as an estimate, show uncertainty and data-quality caveats where possible,
   and clearly state that the app is a planning aid rather than an official
   warning, survey, or final engineering design.
7. **Plan for safe maintenance and monitoring.** Record model/data versions,
   monitor changes in data sources and prediction quality, and establish a
   review process before updating deployed model artifacts.
