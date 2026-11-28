========================================================================
PLACE YOUR EARTHQUAKE CATALOGUE IN THIS FOLDER
========================================================================

Required file name:

    Area_B_Earthquake_Catalogue_M3.csv

Full path after extraction:

    Earthquake_Declustering_Project/data/Area_B_Earthquake_Catalogue_M3.csv

This is the fixed catalogue that was already prepared for the project
(USGS ComCat, Western-Central Himalaya, 26-34 N / 75-86 E, 2000-2025,
M >= 3.0, 1342 earthquakes).  Do NOT download a different catalogue and
do NOT change the study region: the project is built around this file.

No catalogue is bundled with the ZIP because it is your own dataset.


Supported file layouts
----------------------
The loader accepts several common layouts, so you can keep the file
exactly as you already have it:

1) A CSV exported from the USGS ComCat web interface, with a header
   row, for example:

       time,latitude,longitude,depth,mag,magType,...
       2000-01-01T00:00:00.000Z,30.12,80.45,10.0,4.2,mb,...

2) A CSV with your own header names such as:
       Date, Time, Latitude, Longitude, Magnitude, Depth
   (the loader recognises "time"/"datetime", "lat"/"latitude",
   "lon"/"long"/"longitude", "mag"/"magnitude", "depth").

3) The 10-column headerless text format of the original MATLAB code:
       year month day hour minute second latitude longitude magnitude depth

Before using the catalogue the program:
  * converts the origin time to UTC,
  * removes missing/invalid values and duplicate records,
  * keeps only 26-34 N, 75-86 E, 2000-2025, M >= 3.0,
  * sorts the events chronologically,
  * writes the cleaned catalogue to data/processed_catalogue.csv.

You can check how many events were kept by running menu option 1.
If the program reports a very different number from 1342, compare your
file with the filters above (region, years, magnitude) before continuing.
