import './globals.css';
import { Analytics } from '@vercel/analytics/next';

const title = '8 Ball Against an LLM';
const description = 'Play 8-ball against a language model. Aim, set power and spin, and take your shot.';

export const metadata = {
  metadataBase: new URL('https://llm-8-ball.vercel.app'),
  title,
  description,
  alternates: { canonical: '/' },
  openGraph: { title, description, type: 'website', siteName: title, url: '/' },
  twitter: { card: 'summary_large_image', title, description },
};

export const viewport = { width: 'device-width', initialScale: 1, themeColor: '#10271e' };

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>
        {children}
        <Analytics />
      </body>
    </html>
  );
}
