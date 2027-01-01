
## Autoencoder stopping check, 09:14 GMT before reading aggregate resamples

The primary comparison above uses the same steps. A stronger comparison lets
the autoencoder choose its own stopping step as well. Use the same existing
aggregate score files from stage 313 for P1 (own stop) as for P1t (equal steps).
Report the gain against the highest of those four scores on each draw. This
deliberately gives the autoencoder the benefit of choosing on the same data.
Also show each of the four families. I expect the gain from averaging to hold,
and the remaining lead to be smaller against a stronger comparison.
