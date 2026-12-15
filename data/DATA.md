# Data

Obtain each dataset directly from its provider under the applicable terms.
Paths below are relative to the repository root.

## Twitch-Explicit

Mutual-follower networks of Twitch streamers grouped by broadcast region. We use
DE, ENGB, ES, FR, and PTBR.

Source: the public MUSAE release accompanying the multi-scale attributed node
embedding paper cited in the bibliography.

Expected layout, read by `src/twitch_loader.py`:

```
data/twitch_raw/twitch/<REGION>/musae_<REGION>_edges.csv
data/twitch_raw/twitch/<REGION>/musae_<REGION>_features.json
data/twitch_raw/twitch/<REGION>/musae_<REGION>_target.csv
```

## Facebook-100

Friendship networks of one hundred United States universities from a September
2005 snapshot. We use Amherst41, Cornell5, Johns Hopkins55, and Reed98.

Source: the Facebook100 release accompanying the social-structure paper cited in
the bibliography. This dataset is distributed under the providers' terms, so it
is not included here.

Expected layout, read by `src/fb100_loader.py`:

```
data/fb100/<School><Number>.mat
```

Each `.mat` holds a sparse adjacency `A` and a `local_info` attribute matrix.

## Cai insurance experiment

Weather-insurance randomized field experiment for rice farmers in rural China.
Fully real outcomes, no simulation.

Source: Harvard Dataverse, DOI 10.7910/DVN/CXDJM0. The file
`cai_insurance_SOURCE.txt` in this directory lists the exact file identifiers,
the variables used, and the download procedure.

Expected layout, read by `scripts/cai_casestudy.py`:

```
scripts/data/cai_insurance/0422survey.dta
scripts/data/cai_insurance/0422structure_all.dta
scripts/data/cai_insurance/0422allinforawnet.dta
```

## Observed and simulated variables

On Twitch and Facebook-100 the graphs and the node covariates are real. The model in
`src/data.py` simulates the treatment and outcome on these networks.
On the Cai experiment nothing is simulated: the treatment is the randomized
information session and the outcome is observed insurance take-up.
