# Benchmark input data

`NC_005816.fna` is the complete sequence of plasmid pPCP1 of *Yersinia pestis*
biovar Microtus str. 91001 (NCBI RefSeq NC_005816.1, 9609 bp), copied
byte-for-byte from Biopython's test data:

    https://raw.githubusercontent.com/biopython/biopython/f23bc77a77f290127d9e7525194b164ba5f4a3f3/Tests/GenBank/NC_005816.fna
    sha256 ecf45b132b98f149284dd214eea45801d6bab2de084f8843f366351d80fd4a3f

It is the public, real-genome input to the dinucleotide-shuffle task in
`bench/run.py`. The other inputs (lalonde, the synthetic confound frames, the
29-mer and `"ACG"*40+"T"`) are the repo's own fixtures under `tests/`.
