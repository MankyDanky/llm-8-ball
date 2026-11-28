import './globals.css';

export const metadata = {
  title: '8 Ball Against an LLM',
  description: 'Play eight ball against a trained pool bot.',
};

export const viewport = { width: 'device-width', initialScale: 1, themeColor: '#10271e' };

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
