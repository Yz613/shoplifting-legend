# Flow 3: Context-Aware Store Logic & Zones
### Goal
Suppress alerts in high-traffic or benign context areas such as checkout, and filter out false overlaps caused by 2D perspectives.

### Implementation Steps
1. **Camera Zones:**
   - Define a conceptual `checkout_polygon` for each test video (or universally applied region for demo purposes).
   - Compute if a person's centroid resides within this polygon.
   - If in the checkout zone, massively suppress alert generation (as benign transferring of items into bags is expected).
2. **Cart/Basket Suppression:**
   - Detect shopping carts (`shopping cart`) and baskets.
   - If a person is directly adjacent/overlapping a cart, suppress generic dropping-item-into-bag alerts, as they are likely just loading their cart.
3. **Scale Normalization:**
   - Replace hard pixel thresholds indicating "pocket region" (`40px`) with a relative scale based on the person's bounding box width (`w * 0.15`).
   - This prevents false positive overlaps when a person is standing extremely far away from the camera.
