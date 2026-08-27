| #  | Element                         | Part                            | Vendor   | Role                                                                                                      |
|----|---------------------------------|---------------------------------|----------|-----------------------------------------------------------------------------------------------------------|
| 1  | Optical parametric generator    | Ekspla PG400                    |          | Tunable output; drives the whole bench                                                                    |
| 2  | Collimating lens                | Thorlabs LA1433-C               | Thorlabs | Spherical; collimates the OPG output                                                                      |
| 3  | Shutter                         | Thorlabs SH05R                  | Thorlabs | Motorised; gates single shots onto the device                                                             |
| 4  | Fold mirror                     | Thorlabs PF10-03-P01            | Thorlabs | Turns the beam down the attenuator column                                                                 |
| 5  | Polariser (fixed)               | Thorlabs WP25M-UB               | Thorlabs | Wire grid; rejected beam is dumped; also on reject_pol1                                                   |
| 6  | Polariser (rotating)            | Thorlabs WP25M-UB               | Thorlabs | Wire grid on a motorised rotation mount; sets pulse energy; also on reject_pol2                           |
| 7  | Iris                            | Thorlabs ID25Z                  | Thorlabs | Trims the beam wings                                                                                      |
| 8  | Fold mirror                     | Thorlabs PF10-03-P01            | Thorlabs |                                                                                                           |
| 9  | Flip mirror                     | Thorlabs PF10-03-P01            | Thorlabs | Flips in to divert the full beam to the M-squared arm; also on m2_branch                                  |
| 10 | Wedge beamsplitter              | Thorlabs BSF2550                | Thorlabs | Non-parallel faces; two surface reflections feed the diagnostics; also on pickoff_energy, pickoff_profile |
| 11 | Fold mirror                     | Thorlabs PF10-03-P01            | Thorlabs |                                                                                                           |
| 12 | ND filters                      |                                 |          | Coarse energy trim                                                                                        |
| 13 | Periscope mirror (lower)        | Thorlabs PF10-03-P01            | Thorlabs |                                                                                                           |
| 14 | Periscope mirror (upper)        | Thorlabs PF10-03-P01            | Thorlabs |                                                                                                           |
| 15 | Fold mirror (on stage)          | Thorlabs PF10-03-P01            | Thorlabs | First of the stage-mounted delivery optics                                                                |
| 16 | 2x expander                     | Thorlabs GBE02-C                | Thorlabs | Achromatic Galilean, 2x; also on main_2x                                                                  |
| 17 | 5x expander                     | Thorlabs GBE05-C                | Thorlabs | Achromatic Galilean, 5x; also on main_5x                                                                  |
| 18 | Aspheric lens                   | Thorlabs AL100200-C             | Thorlabs | 100 mm diameter, 200 mm EFL; also on main_focus                                                           |
| 19 | ROIC                            |                                 |          | Device under test                                                                                         |
| 20 | M-squared lens                  |                                 |          | Forms the waist the camera scans through                                                                  |
| 21 | Profiler, M-squared kit         | DataRay WinCamD-LCM-NE-1310     | DataRay  | Scans the waist to measure beam quality                                                                   |
| 22 | Energy meter                    | Coherent J-10MB-LE EnergyMax    | Coherent | Shot-by-shot pulse energy from the first surface reflection                                               |
| 23 | Beam profiler                   | DataRay WinCamD-LCM-NE-1310     | DataRay  | Delivered spatial profile from the second surface reflection                                              |
| 24 | Beam stop                       |                                 |          | Dumps the rejected polarisation                                                                           |
| 25 | Beam stop                       |                                 |          | Dumps the rejected polarisation                                                                           |
|    | **Not on a beam path**          |                                 |          |                                                                                                           |
| 26 | Nd:YAG pump laser               | Ekspla PL2230                   |          | Pump source                                                                                               |
| 27 | Dewar                           |                                 |          | Cooled enclosure; entrance window faces the delivery optics                                               |
| 28 | Translation stage               |                                 |          | Carries the M-squared camera through the waist                                                            |
| 29 | Translation stage, X            | Newport IMS300LM-S              | Newport  | Across the beam, in the table plane                                                                       |
| 30 | Newport stage stack (X / Z / Y) | IMS300LM-S, IMS300LM-S, IMS300V | Newport  | Vertical, out of the table plane                                                                          |
| 31 | Translation stage, Z            | Newport IMS300LM-S              | Newport  | Along the beam; sets focus depth in the device                                                            |
