import numpy as np
import matplotlib.pyplot as plt
# Define your function for delta_z
def delta_t(delta_z):
    # Replace this with your actual function
    # Example: delta_z = delta_t**2
    dz = -175*np.log(875-delta_z)+175*np.log(875-0)
    return dz

delta_z_values = np.linspace(0, 700, 100)

# Compute delta_z values
Delta_t = delta_t(delta_z_values)
print(Delta_t)
# Plot
plt.figure(figsize=(10, 6))
plt.plot(delta_z_values,Delta_t, label='Δt(Δz)')
plt.xlabel('height in meters')
plt.xlim([0,750])
plt.ylim([0,350])
plt.ylabel('time in seconds')
plt.title('Fall time from a height above the melting layer to the bottom of the melting layer')
plt.grid(True)
plt.legend()
plt.savefig("fall_time.png")

plt.close()

# Define the parameters
d = 400  # Starting height (not visible in the plot)

# Define the height range
heights = np.linspace(d - 400, d + 900, 500)  # Extend range for clarity

# Define the velocity based on height
velocities = np.where(
    heights < d, 5,
    np.where(
        heights > d + 700, 1,
        5 - (4 / 700) * (heights - d)  # Linear decrease between d and d+700
    )
)


# Plot with custom y-axis labels for d and d+700
plt.figure(figsize=(8, 6))
plt.plot(velocities, heights, label='Fall speed', color='blue')

# Set custom y-ticks and labels
plt.yticks([d, d + 700], ['d', 'd+700 m'])
plt.axhline(y=d, color='gray', linestyle='--', alpha=0.5)
plt.axhline(y=d + 700, color='gray', linestyle='--', alpha=0.5) 
plt.axhline(y=0, color='black', linestyle='--', alpha=0.5)
# Labels and title
plt.xlabel('Fall speed')
plt.ylabel('Height')
plt.title('Fall speed as a function of height.')
plt.grid(True, axis='x')

# Show the plot

plt.savefig("fall_speed.png")


import rasterio
from matplotlib.colors import LogNorm
# Plot with custom y-axis labels for d and d+700
# Open the GeoTIFF file

with rasterio.open('suomi_korkeusalueet_luvuilla_square.tif') as src:
    data = src.read(1)  # Read the first band
    print(data.min())
#norm = LogNorm(vmin=data.min(), vmax=data.max())
# Create a colormap for the classes
# Plot the data
fig, ax = plt.subplots(figsize=(10, 10))

#im = ax.imshow(data, interpolation='none')
plt.imshow(data, norm=LogNorm(), cmap='viridis')
plt.colorbar(label='Logarithmic Scale')
# Add a colorbar as a legend
#cbar = fig.colorbar(im, ax=ax)

# Set title and labels
ax.set_title('Elevation zones raster')
ax.axis('off')  # Hide axes
plt.savefig("zones_raster_logarithmic_scale.png")