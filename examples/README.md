# Examples

The supported public interface accepts a prepared AnnData object; see the root
README for its input contract. The files here show exploratory loading and
validation workflows for local Space Ranger data.

Install the optional dependencies first:

```bash
python -m pip install -e ".[validation]"
```

`run_visium_hd.py` uses `preprocessing.py` to load a local Visium HD output and
then runs `spotcleanhd.SpotCleanHD`. The paths in these scripts are examples and
must be changed to match your local data. They are not part of the installed
package API.
