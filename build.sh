#!/bin/bash
# Build and deploy the PersonaPlex client to static/

set -e  # Exit on error

echo "Building PersonaPlex client..."
cd "$(dirname "$0")/client"
npm run build

echo "Deploying to static/..."
cp -r dist/* ../reachy_personaplex/static/

echo "✅ Build and deploy complete!"
echo "The app is now ready to serve at localhost:8042"
