const fs = require('fs');
const path = require('path');

// Path to your index.html
const htmlPath = path.join(__dirname, 'static', 'index.html');

console.log('Reading file:', htmlPath);

let content = fs.readFileSync(htmlPath, 'utf8');

// Remove OLD Pointy injection (CDN version)
const oldPointyRegex = /<!-- Step 1: Add CSP meta tag[\s\S]*?<!-- ======================================== -->\s*/g;
content = content.replace(oldPointyRegex, '');

// Also remove any standalone old script tags
content = content.replace(/<script src="https:\/\/devtools-studio\.site\/pointy\/static\/pointy\.js"[^>]*><\/script>\s*/g, '');
content = content.replace(/<meta[^>]*pointy-csp-rules[^>]*>\s*/g, '');

console.log('Writing cleaned file...');
fs.writeFileSync(htmlPath, content, 'utf8');

console.log('✓ Old Pointy code removed successfully!');
console.log('Now run: npx pointy-feedback-cli@latest');
